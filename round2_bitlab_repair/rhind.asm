; Windows x64. RCX input, RDX output, R8 count, R9 unsigned factor.
; Two's complement additions, caller checks int64 range.
.code
rhind PROC
    test r8,r8
    jz done
next_value:
    mov r10,[rcx]
    mov r11,r9
    xor eax,eax
again:
    test r11,1
    jz skip_add
    add rax,r10
skip_add:
    shl r10,1
    shr r11,1
    jnz again
    mov [rdx],rax
    add rcx,8
    add rdx,8
    dec r8
    jnz next_value
done:
    ret
rhind ENDP
END
