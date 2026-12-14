"""WampYr router backed by native five-level SISO bricks."""
from brick_cluster_charlm import BrickCluster
from mamba3_brick_lm import Mamba3QuinaryBrickLM


class Mamba3BrickCluster(BrickCluster):
    def _spawn(self):
        idx = len(self.bricks)
        self.bricks.append(Mamba3QuinaryBrickLM(self.V, self.D_brick, seed=self.seed + 1000 * idx))
        from brick_cluster_charlm import _OnlineGaussian
        self.brick_pos.append(_OnlineGaussian())
        return idx

    @classmethod
    def load_state(cls, state):
        from brick_cluster_charlm import _OnlineGaussian
        n_bricks = int(state["n_bricks"])
        V = int(state["V"]); D_brick = int(state["D_brick"]); seed = int(state["seed"])
        cluster = cls(V, D_brick, seed)
        from brick_cluster_charlm import NEG_FREEZE_AT_N
        cluster.neg = _OnlineGaussian(freeze_at_n=NEG_FREEZE_AT_N)
        cluster.neg.n = int(state["neg_n"])
        cluster.neg.sum = state["neg_sum"]
        cluster.neg.sumsq = state["neg_sumsq"]
        cluster.doc_freq = state["doc_freq"]
        cluster.n_docs = int(state["n_docs"])
        fields=list(state.keys())
        for i in range(n_bricks):
            brick = Mamba3QuinaryBrickLM(V, D_brick, seed=seed + 1000 * i)
            prefix = f"brick{i}__"
            bstate = {k[len(prefix):]: state[k] for k in fields if k.startswith(prefix)}
            brick.load_state(bstate)
            cluster.bricks.append(brick)
            pos = _OnlineGaussian()
            pos.n = int(state[f"pos{i}__n"])
            pos.sum = state[f"pos{i}__sum"]
            pos.sumsq = state[f"pos{i}__sumsq"]
            cluster.brick_pos.append(pos)
        return cluster
