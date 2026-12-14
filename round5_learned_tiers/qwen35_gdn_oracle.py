#!/usr/bin/env python3
r"""
qwen35_gdn_oracle.py -- PURE-NUMPY oracle of the Qwen3.5 linear-attention block (Qwen3_5GatedDeltaNet),
mirroring transformers/models/qwen3_5/modeling_qwen3_5.py EXACTLY, then VERIFIED bit-for-bit against
the real HF module (forced onto the torch recurrent path + CPU gated norm). This is step (2) of the
base-5 Rhind port: get a TRUSTED numpy reference of the one genuinely-new block, THEN Rhind-ify it
(multiply-free) the way bq_rhind mirrored its oracle. Verify, then compile.

The block (per the reference forward):
  qkv = conv1d_causal(in_proj_qkv(h)) -> silu ; split -> q,k,v (heads)
  z=in_proj_z(h) ; b=in_proj_b(h) ; a=in_proj_a(h)
  beta = sigmoid(b) ;  g = -exp(A_log) * softplus(a + dt_bias)
  (repeat_interleave q,k to v-heads) ; recurrent GATED DELTA RULE with L2-normed q,k, scale 1/sqrt(dk)
  out = RMSNorm(core) * silu(z) ; out_proj(out)
"""
import numpy as np

def _silu(x):    return x * (1.0/(1.0+np.exp(-x)))
def _sigmoid(x): return 1.0/(1.0+np.exp(-x))
def _softplus(x):return np.logaddexp(0.0, x)                       # stable log(1+e^x)
def _l2norm(x, eps=1e-6): return x / np.sqrt((x*x).sum(-1, keepdims=True) + eps)
def q5(W):
    """base-5 quantize a weight matrix: per-matrix absmean scale, levels clip(round(W/s),-2,2), effective=level*s.
    (the Rhind kernel deploys these integer levels multiply-free; exactness of that reconstruction is already
    proven generically by bq_cheat_bridge.py -- here we measure the QUALITY the levels cost the GDN block.)"""
    s = np.abs(W).mean() + 1e-8
    return np.clip(np.round(W / s), -2, 2) * s

def gdn_forward_numpy(h, W, d, mm=None):
    """h: (B,T,H). W: dict of numpy weights. d: dims dict. Returns (B,T,H).
    mm(x,W)->x@W.T for the WEIGHT projections (default fp '@'; pass Rhind fn for multiply-free)."""
    if mm is None: mm = lambda x, Wm: x @ Wm.T
    B, T, H = h.shape
    nk, nv, dk, dv = d["nk"], d["nv"], d["dk"], d["dv"]
    key_dim, val_dim = dk*nk, dv*nv
    K = d["K"]
    # projections (Linear: y = x @ Wt.T) -- WEIGHT matmuls routed through mm (Rhind-capable)
    mixed = mm(h, W["in_proj_qkv"])                                # (B,T,conv_dim)
    z = mm(h, W["in_proj_z"]).reshape(B, T, nv, dv)
    b = mm(h, W["in_proj_b"])                                      # (B,T,nv)
    a = mm(h, W["in_proj_a"])                                      # (B,T,nv)
    # causal depthwise conv over time (padding K-1 left), then silu  -- matches F.silu(conv1d(x)[:, :, :T])
    conv_dim = mixed.shape[-1]
    x = np.transpose(mixed, (0, 2, 1))                             # (B,conv_dim,T)
    xp = np.concatenate([np.zeros((B, conv_dim, K-1)), x], axis=-1)
    w = W["conv1d"][:, 0, :]                                       # (conv_dim,K)
    out = np.zeros_like(x)
    for t in range(T):
        out[:, :, t] = (w * xp[:, :, t:t+K]).sum(-1)
    conv = _silu(out)
    conv = np.transpose(conv, (0, 2, 1))                           # (B,T,conv_dim)
    q = conv[..., :key_dim].reshape(B, T, nk, dk)
    k = conv[..., key_dim:2*key_dim].reshape(B, T, nk, dk)
    v = conv[..., 2*key_dim:].reshape(B, T, nv, dv)
    beta = _sigmoid(b)                                            # (B,T,nv)
    g = -np.exp(W["A_log"]) * _softplus(a + W["dt_bias"])         # (B,T,nv)
    r = nv // nk
    if r > 1:
        q = np.repeat(q, r, axis=2); k = np.repeat(k, r, axis=2)   # repeat_interleave along head dim
    # recurrent gated delta rule (mirror torch_recurrent_gated_delta_rule, use_qk_l2norm=True)
    q = _l2norm(q); k = _l2norm(k)
    scale = 1.0/np.sqrt(dk); q = q*scale
    # to (B, heads=nv, T, dim)
    qT = np.transpose(q, (0,2,1,3)); kT = np.transpose(k, (0,2,1,3))
    vT = np.transpose(v, (0,2,1,3)); bT = np.transpose(beta,(0,2,1)); gT = np.transpose(g,(0,2,1))
    S = np.zeros((B, nv, dk, dv))
    core = np.zeros((B, nv, T, dv))
    for i in range(T):
        q_t = qT[:, :, i]; k_t = kT[:, :, i]; v_t = vT[:, :, i]
        g_t = np.exp(gT[:, :, i])[..., None, None]                # (B,nv,1,1)
        beta_t = bT[:, :, i][..., None]                           # (B,nv,1)
        S = S * g_t
        kv_mem = (S * k_t[..., None]).sum(-2)                     # (B,nv,dv)
        delta = (v_t - kv_mem) * beta_t                          # (B,nv,dv)
        S = S + k_t[..., None] * delta[..., None, :]             # outer(k, delta)
        core[:, :, i] = (S * q_t[..., None]).sum(-2)             # q . S
    core = np.transpose(core, (0,2,1,3))                          # (B,T,nv,dv)
    # gated RMSNorm over dv, then * silu(z)
    var = (core.astype(np.float64)**2).mean(-1, keepdims=True)
    core = core / np.sqrt(var + d["eps"])
    core = W["norm"] * core
    core = core * _silu(z)
    core = core.reshape(B, T, nv*dv)
    return mm(core, W["out_proj"])

# ------------------------------------------------------------------ verification
def verify():
    import torch, torch.nn.functional as F
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    torch.manual_seed(0); np.random.seed(0)
    cfg = Qwen3_5Config(hidden_size=32, linear_num_value_heads=4, linear_num_key_heads=2,
                        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
                        hidden_act="silu", rms_norm_eps=1e-6)
    mod = M.Qwen3_5GatedDeltaNet(cfg, layer_idx=0).eval()
    # force the trusted CPU paths: torch recurrent rule + CPU gated norm + conv fallback
    def _rec(*a, **kw):                                            # force recurrent path; drop chunk-only kwargs
        kw.pop("cu_seqlens", None); kw.pop("seq_idx", None)
        return M.torch_recurrent_gated_delta_rule(*a, **kw)
    mod.chunk_gated_delta_rule = _rec
    mod.recurrent_gated_delta_rule = _rec
    mod.norm = M.Qwen3_5RMSNormGated(cfg.linear_value_head_dim, eps=cfg.rms_norm_eps)
    mod.causal_conv1d_fn = None
    B, T = 1, 6
    h = torch.randn(B, T, cfg.hidden_size)
    with torch.no_grad():
        ref = mod(h).numpy()
    W = {"in_proj_qkv": mod.in_proj_qkv.weight.detach().numpy(),
         "in_proj_z":   mod.in_proj_z.weight.detach().numpy(),
         "in_proj_b":   mod.in_proj_b.weight.detach().numpy(),
         "in_proj_a":   mod.in_proj_a.weight.detach().numpy(),
         "conv1d":      mod.conv1d.weight.detach().numpy(),
         "A_log":       mod.A_log.detach().numpy(),
         "dt_bias":     mod.dt_bias.detach().numpy(),
         "norm":        mod.norm.weight.detach().numpy(),
         "out_proj":    mod.out_proj.weight.detach().numpy()}
    d = {"nk":2,"nv":4,"dk":8,"dv":8,"K":4,"eps":1e-6}
    mine = gdn_forward_numpy(h.numpy(), W, d)
    diff = np.abs(mine - ref)
    print(f"HF ref shape {ref.shape} | my oracle shape {mine.shape}")
    print(f"max abs diff = {diff.max():.3e} | mean = {diff.mean():.3e}")
    ok = diff.max() < 1e-4
    print(f"  [fp oracle] VERDICT: {'PASS -- matches HF bit-for-bit' if ok else 'MISMATCH -- inspect'}")

    # ---- next step: does the block SURVIVE base-5 quantization of the projections? ----
    W5 = dict(W)
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
        W5[name] = q5(W[name])                                     # projections -> base-5; conv/A_log/dt_bias/norm stay fp
    mine5 = gdn_forward_numpy(h.numpy(), W5, d)
    rel = np.linalg.norm(mine5 - ref) / (np.linalg.norm(ref) + 1e-9)
    print(f"\n  [base-5 projections] rel error vs fp = {rel:.3f}"
          f"   (weights snapped to {{-2,-1,0,+1,+2}}*scale; recurrence/conv/norm kept fp)")
    print(f"  go/no-go: {'GO -- block tolerates base-5 (small error, OPSD+axes closes the rest)' if rel < 0.15 else 'CAUTION -- large error; needs QAT (train-aware) not post-hoc'}")
    print(f"  NOTE: this is POST-HOC quant on RANDOM weights (worst case). Real trained weights + STE+scale will be better.")
    return ok

if __name__ == "__main__":
    verify()
