"""Compressed Unicode character-class and NFC quick-check lookup table matching ``tokenizers``."""

import base64
import zlib

# Class nibble (low 4 bits): 0=other, 1=space, 2=N, 3=M, 4=Lu, 5=Ll, 6=Lt, 7=Lm, 8=Lo.
# High bit (0x80): set on code points that may change or compose under Unicode NFC.
C_OTHER = 0
C_SPACE = 1
C_NUM = 2
C_MARK = 3
C_LU = 4
C_LL = 5
C_LT = 6
C_LM = 7
C_LO = 8
FLAG_NFC_UNSAFE = 0x80

_TABLE_B85 = (
    "c-rmVi*}=`0sv5^CPzPe&T`JW`Rp6t_(qeaZD#LIo0ky;1Vl$dX#J{$ndw^}z4ndEs^;_Ss`Wq?!!P<6gzBpwMHQE|;Jf!%!|tA3"
    "PX6q_vGdb@t9?@atJZP33@@&iez8jzLi17m<XTkA6nB?@uI<15IJJviF4yxvZOS#VxU`WTefF4Q<FkCGDihP!gZQmH<g@ZsK3BH4"
    "K$S-S3zvHd&hK0EyWL4Hzw0s^n*3cZ%9oVHZOYI_xo#E;ZQdPsG%xo{Q<DW*cCs`+wih1$32Dg`x}uhxP^SuHxc@Z&`dV^b_i@+~"
    "uY6~HwS0KG7{hUUabKwTe4*&Kpn1&mI+e<M;6r@sl$a&PUIe!?BYfHxWrJd^J>FeOAJMkX3}H3O^-{y~{i}I-*$Qp)`R4K=TIQ~="
    "N0XB%U*AVIE9@#sPv%J(=S$_jwxV6>tyL{I>NVx_tPMj7HNP7PRMbVbS-21Xo?i8DIiz3p=XMLT@T>22`(sfRfFb-Qd-lV>)&HvS"
    "LmPS@eiw2b_^k-HSt+ekJBtcXy!~|`yWzJ_qwUW^^IOh$=vn&rA4K0gmj3hb<L&RZsY(B07Je~_N64bG--XlUL>*QL{U_t7wE@*Z"
    "wHq>Qf3{XjjDqggkdXZI_v7s!!fzXq(ABPM>E9>EDE-sI4}0NfS(o|q@W-VujQ0Pn@Rw@1S@?Y&mkpKjIQ%#wb&#X-A7^f{n-F0r"
    "tRXaAfG$3v-!o=MZCRF9fv;72O=~pnALLnE?S++MwyrJbTPYvnkB0E;wy;?s4@=?ic6P!-2Vf||^F60qbKUQ1lKURSt&jX|;ZNt*"
    "My5MXXj80fqM~NL?21(LZ1N{+Yle(0!&&D#A$9cYU1yr#!=mkD{o8#v`e<pjWxwClEk(6~iQVnyIO=kszkTm<S4UvCzuXf$-9^-R"
    "hRN%r-+wfm@TBc{C`CftV_vLCLRdOTi(NiNx1WShJZ6De;hw$qYkRyRJT>$X9VV}~e^r~j)jST}%(d^Ywy&Y-@IBJ~nl{99Wft1e"
    "r=pzqyf^x1b+2Q&Jx?71I+h##`cn?U%V(B{<n#}5$_^dur~`ax6sGI1p3DF3<!8;zBmKX!>s~%MToua2B07xEC6>>8d3ZFNkHH<3"
    "ofrU`Zc{m~Vb+p=F_OEXM~PM~dSJY7CC20MPu4f(;`zWLJ$~J}n&?Eq(f&@o@IoSo#Uj$wA#GJs+}|yZjn6Nhdpcyit|tZe=n1RK"
    "^*jDNdUp0iNTc&xT{#@e$MpQy-tytn{LGgBFa8;p|EHDoI@Ig?^H2D%DZ$n2Kh^8{RlU~g^R|5d*M|S+5`O<4Eq{OY@4vq~oAqS-"
    "@vno`>umXtd>DVO>h)=TnXjM9O)?wYFQfKmv4yyFBM03X_-p-EbP2;H{HcEb++Q~*yQ@m%+N5%`Kz9P~x_Fqk<8nPRUdGp`b{!7;"
    "c)%-SB8T{Hdxi9YCp6iTVAl(-|GNyA<z2c9S=$5L$F4(7KE`V|_5QRz;vK5t)Z_oqeCK+8{Bb&t)g7+v4N%UnJ~{Tddj;V!xjp8+"
    ")CcH!@v+}kY0FD{V19oiFP?mYW^(Sd8Vo2t@%&`9DThxgeDe9yHo?=!XCJ-ZBfY1Zwp=*amp$C;)mMHhC#3-Z00000z8B|z00000"
    "00000000000000000000exO_u05A5!`3&=R9#e@PrO8724Kr;nXV0;jn2R#YvS?1?kZ&!W=VkevE&GUOu}z!jxHH|t>w|Mq=h4L2"
    "*J$?ZHlSi7jAr)i%fg)5?OWB%)|YCo>hAruO}mGa=hrrEvion@Jz0`f>dC76=~o}Se{>w1EIa=FY@*E8=aZe!c-_aLn#(tf%lA%*"
    "^=#P*Q7V(`qk8)fr$D(H*gbQn+uy`4U)-OIBhwj=lRVzOY*=KT{wrO}>XYnD-j_w4g>5$8AIf6ADHzx9ZN%?IKTfqSKGVmQ`PZ-M"
    ">Pn=4)y|xLeX;{N7pl$P%O3y$0000000000;4ul;lb^bjHvj+t000000K9=4k)pU2)t}*w_H_}zdEP72J1zgad-YA<Y6?er8!na^"
    "ue|*mZtcH50bhDG&>|O1eaV$s&q@5VYe=o{rr(*~OLe;Z^zNyT*0)W--!}VZ_s0yERig@I>HeQfsebI%`gy*;1><rvdOTVlHo{qc"
    "FYJ`w@SQ8G<!n!I`ipBTY1j1f&QJOE{japreSV)Vcd}q_b)&3WT%dn)pga#%=`&h`cs*gcaILx|dgA?v4`t?bhe?U+cC|dNppO=-"
    "M=P2*n$u_xk8$*;n-Ye{C&Wh|?y<IGFNOD7!giK{JXt(7!PDyB=4SW@Hov`re%Re__ZCP@=k;duc>5CC)oz5J(muSP{o6^HD)#d>"
    "?N~RYsBaA4bo;Y1E4$9#Uc=nBU*%rL>@==>pMRvLU)XML`}}@R`iI^9f1~`53UqS0I$8c-*8e^k{^hu(@tY$?37XnlTRT1+&!>?W"
    "t5I%_uJheP#W%Be6m+0~)tN9aXy?mbR_@F%6lL!A{t^w4?Chl5rR(JWx=}am?X9OKVJW85!Ia54URGZnf-jGTKLpu@nWfcdEBkMm"
    "HpSFvW6Q}};w?(4PU@c1`Sc&Bd_Ry^)(v@FWQ(=z*i5gGlJ;$)-{YP=rTuC9pJ6>N=h~}mT3)7!P}j=w;r42iJ{|SC7oDOXG;Mx|"
    "oXv*FRv!(6r_({yIDqtCco;UU3My+hqkdgv<LWTWp5OjYX5WfR;Us;_-OBl~dZ)?Qq6o$6`0Y1$Zu9$b`_-nSD|yfE|1C|uR&0%*"
    "KQH`op6~X@(qgjNqg`m^R>lv1Z2#>1ZvUFW<44COcZx$)^N)@t!*&{U_5HmCD8^IpJ-hxnd|q%;LzGopv9<moN0W;|*)}xM>B4eh"
    "ec59*%cNrYCdaEkZvWjmznOCKZy}TV_NO><yq9#wBU==<Pg6hM|4i+A_2Ji*K-~mZ)xdW8rmViNSVrmk)A}<%VE-7EpSr`GcoKY8"
    "#fEu1IOJFMIop%6zkS8{AMm*sC%t}r_SxRD{?W<;0Pv#oK@WFU9cKY&k9D)flQ-%Y0002^PKWZ6foGK^00000008)E+o!eW_aSjV"
    "4glW2{e$f*e)g7Hz2DrEVsUK!Tle2hGo1!)IuS<{pUqpGuLZ6~`dRWkc}BOopuF4h!zbLI^`(jP<Qg$6vUA$#R8Pm#{XASgLmuCW"
    "aC+Nb4H*Cc0002I599y9d)ICUPXD@;0RR9100000fFGc~r$Bdaf%`w#3LU+eX!}Z`dii4Zp6e}t@>OC00B_{g-L2_6)6UrF!>p7+"
    "0002MVdn25cJwa&+qdtB*zZO+Wz2Z)n6jTsW;&_NqS+G7y1#rIcO(9y`h2-&|I*1tR>J>I&Ci*cTXw$_PJCx6oO|r<F$~SaU5LLE"
    "`e4GN;WR5A5~F((_P^6EKcr-MAl-at#YQ<@Pw%i3;=6tGx>4JF_iBhA(f=LwcTZ1p6(-%~Y$IwxM;rJgLo-?|cRYrL-g5i9L(g(5"
    "{wSI?HGjx{bY8vvN3URN6Q$ptaZk!6<)51$<wN;bWt^VxUt50izajs(_kb)b>;Qk`{t((f)AAAC<Uextg*s^{J!$+ibq4F}wd)g%"
    "$9t7MnE5y_w7(x;7N78Tqo;d~K;33k2R4&7BNW}iPSN}+nq`LN`}gYCQ7~b&l8vUQi(uIL9G<oNOAY`4-nPFhE#PnGE^q(<00000"
    "00000000000000000000000000000000000000000002rQ`jMe0001hb$`S7f$<Rl00000K8x%1000000001L?svj>DSQ9`e7PH}"
    "vVQ=)D`Qju0001x#CRG2008h5u2=#90000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000001hpD+8%$Z-Gw"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000001B&;J3Ibf#h"
)

_cached_table: bytes | None = None


def get_unicode_class_table() -> bytes:
    """The 0x110000-byte lookup table mapping every Unicode scalar value to its class and NFC-unsafe bit."""
    global _cached_table
    if _cached_table is None:
        _cached_table = zlib.decompress(base64.b85decode(_TABLE_B85))
    return _cached_table
