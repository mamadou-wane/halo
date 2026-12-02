"""Compressed Unicode character-class and NFC quick-check lookup table matching ``tokenizers``."""

import base64
import zlib

# Class nibble (low 4 bits): 0=other, 1=space, 2=N, 3=M, 4=Lu, 5=Ll, 6=Lt, 7=Lm, 8=Lo.
# High flags:
#   0x80: NFC_QC != Yes (changes alone, can compose as second char, or unassigned in Python unicodedata).
#   0x40: ccc > 0 and NFC_QC == Yes (already NFC unless immediately preceded by another ccc > 0 char).
#   0x20: unassigned in Python 3.12's unicodedata (must delegate NFC to Rust tokenizers normalizer).
C_OTHER = 0
C_SPACE = 1
C_NUM = 2
C_MARK = 3
C_LU = 4
C_LL = 5
C_LT = 6
C_LM = 7
C_LO = 8
FLAG_UNASSIGNED_PY = 0x20
FLAG_CCC_NONZERO = 0x40
FLAG_NFC_UNSAFE = 0x80

_TABLE_B85 = (
    "c-rmVi*lQ~q5x1D+uQsXKh`tunUl}Z+;mU-nU{xnzp<Sr=~`)G8!!S%NJ3DQB+<7*GBTX>(ufnzv#R-*S@VHRhMzWDkQ85iNsDcn"
    "3%;H{8+QHXeDG&|!pcwlR(w<ZE7oy7w;wL&X0dY}LN%*=b4iP3(%ku<OZ>OKO>wdF`EvXx#$2@(=eW_mdG|>d=3PgMJTd&->Q1^Q"
    "*HQku6|!3;%WlO_{#uAHSv{|Kw=lDG%2pI{^uOeM3E`UW&G&Q2<p<ICJPt$tQ^jUaXx?pzx+)JX<m+moB&OYdd((0~HzifXoet*4"
    "`;NlhKVe%m<;lBN{EbS(A|oUrTX!q7UGbXS@(i3uV3LI>ombB;LTU_;hfXk6sk`FZzRlW0qFqV9zQ`9!pD#(9J*Zx<*CL8?Y1(d2"
    "853!L??bY-feXp982R@(wbIbj+n<e_9?Q%Svbppvmui=9K8^BASPCs)It=n(m`}56nV31>>aaIQ(RD6alEq`GjM9T?a_go`Azxb>"
    "SNa+i%k^4K*KyK@HioL-$)mS<jj<TQExlFYhEV-xP3E{2e_mfh8Gb*P)LT<z{;c>`9e$NO>*2qa|BCQK47~}zco(;z*!S={%B5v&"
    "pE@N_cmK;kR>O~P^X%Kif2e+oL$H5%gyH@-g<snF=DzrE!XL+fy-&9~{?k$Tu>|TwK-$KC9Zr=JWmq9JbNZWBCUcDcxFhZU-{wk*"
    "w&9-C(cc~b3(-HG-iiNC_@(StZEre`|GL^~q9gxWvNQaC`rpRk-)?o{kHgO=bYrG>{4a$+Rl+stUx%M2v5dR5g>paqPDZGL?B)M%"
    ";-;$+5!%dJC;2UIPlzdV8>WA;$4UPH*;(vWwNY8T=jj*=-%~91l8Ga2S<L54F(10K+VIP|uv*|6V)(s1Z7Q9m;AhS|WAi6@nM%5>"
    "{K=Jh=e61R*NH#1*SIm&8AG0Ht1T|uN=dBeVw%-is(Ls0Q@y#BADY@YtD7&qx_Mjl?`eeG+L|s_ox@_KZLh@F^0zK1I<uzQHu(YF"
    "ttpC{b7OP6JdY~=?l?6`uJQc&sa~f%Xf;Py_6(t}K)Z+Rj{LQC`EB8Z2kpmQF%s&NsJVh<;`kdLzUQZ?kCUbVhj%zJALq7jOG}4`"
    "o>Er_Vef2oYW+pqVySw}=XdJXsrj?@Yp5E0_cXr-HRgouRCaY1b#XRsc@IB#+6zT}dm7H)a^`)obZpnZ<rF+i569PR;OpxP-I#68"
    "m%0t$G7h))!qn~6W9h%V{OC+?qIYj>_S~l2-{e^J(225aGK)4nX4%I4d9CZjLGR7D4{oQ^fexVTHrSm`5{yr?$6c%4Hu`Glok%Md"
    "-O=CI-Qr&4cl&-1mN!|QG{eTs*6pjW)ikZ~pa1S{@01G<Pj*Hfey2`HVpbO=X+E_&VD?<gxZbC~t_KB|-RXS!h(GsUojnjz@A_7q"
    "58M1Py#BSed^lG>qvikG{b`r~C))Hml<WKPPx9aD3RCg<NAbD*RIas{AL8d2{*QC={d*Z=z5Mqi{O3R4YK!$moc%4?=i9Jf;^kVG"
    "kyW`qC@(`Vb8o4^2Icvvb3g0UHxo5Pl9WYA{-?PDe<>$*ZechlKZ@TU`RD3lcTtF3inxtSoa@^eE|aHuE6$fre_6uE^!@way!W&1"
    "r?q8X?(o=Mc#kmPcwUqz;el25hpkLkmw2~rd58P|&h2e^=lVw0c!GQ1eW;ty@#3!LZ_6{@rs49k_5Qq2edlt#|1ma)u7g%mw$?#8"
    "zWZd~>)QGM&g^o1P_uFN{=@e;2DXL&C7bJExKw$9eobH2n<_EC#D2Sc!ZlsI0r1Wa`rECzc{_dL^~qvac3)I@-aVf6{g3??;D(D@"
    "yK=+M?}x3e(q^fhZQ0$eUTx)va#0!p00000;A3(92LJ#700000000000000000000;1jxv0^pq;ACGl*e9PG)E{<a=(mQc7@jT#m"
    "q|MHt#2x!aVotNu>6COvAHFUveZ6McWA^N&Gm33L!_19yT&sqS?u;dU=UCL&&cN80&gj=MpmZUOYV_>$#F*LDq@O?kEz%?8Kjp`N"
    "e@>17obOZ~&h>hUadXOlv--`HQ=y2IEdO>p>T1|KbZ(;?|EJUb@1F*;Q=6J?O2+}VN1AOY#uh$x^Y==K<!IR(HYw{4x4c%~6<^r7"
    "`&loreld9M?|<Ch({=KAPWKFF+>i2Zd3$OX385SQ)bqu!ZS<dxq<xl_Nf?tcf63Chp{~mUZJdwutlv$dIwgj$Gvlvcwkr#f=F_#x"
    "^OpzPk#b3~+r#5Stp@-A0000000000kJZ1ad3KSz)(ZgqJrV!_0001hFXokwG<{8rKkbD0Iqgn7E`;~nmu=U-;$!qilgf9m*=uvN"
    "Oh2cD_&2=9e@z5F-6#u>pL@tV8J8#b-|KbPJz~jPejjfA@L8(EY&Cp(>V_gU%uQ>;4<F{ny3xkA&&P}t&a<ld3(x<Y$`$(_t$)3)"
    "Cwo8N^j_QR`(ad8#E-p|Erc^YEv)3;_44;m-&Psp<YkZUZ4)m?jSi7=QW%!($usZg$o~BOC);xO@taz+<#b$KfBU4|nT4C@M!)RH"
    "&t*}%Vfm13-Q}iCf9Y-Us`Ew<d>-+x#2h}ac+0kKea`Zp^5>rNs(W~LH*>hz?Q3`Qhr1Hm*L;P)571bA+%5TQDZW+{R-+7r>t^ku"
    "4=jK4*IhXwRAux0e@94Go~qweoEzhLPzu~tzl6Bjh49;Yey#cN)cS8FVv4OF*J=BjA;r_-Lwuh9DLZ9#V{ffuj`deIOqk(W=}P6A"
    "tW~~S<1bmRZkzNTwu2AH{^I#wn+kIoXMTPsBD*_!F#o?>`}<({=l!PoZ}#X#=+@TSs33|d@qdk?X8ra1=cIhWw?g>!@1(DLfBD*}"
    ")Q$|6W##$mFoZ#aW{0<IWqhGdF}ZxabUH|yLT2mnR`;shal9^+4Qog1p+Q*E;czfnr&wK1@T~Z18+^7m{5Hs24D-}!T`!bpGskbX"
    "ZHTE`cW1NEKaKD1(U#&Q|HeJ>-;epGBQGmPc<GL3loZp$+==h(_J$2{pT&N{eA`bCsefYoGt6(xvGJyQsWz4V<zPnL?yK1*{jk?7"
    "&pLIs2%-AT$~JM~)^2PuE0zs)e`>$<s?W;uV(j<E^SSW*trp($f-F?;3cug_#bG}E;r0Ju^sP=V?De09BwKA5><zj-5O3wbB4LZx"
    "-(3Ct(H-0UD&LknKhw2W=e$R^|3*WvCEe0&9RG_~s`iE7D}w9tV7@)pI=KH$BzMPk8+PG-_Ww$M{IJiG_t?IB`z4oazi!Fj`LIw4"
    "RtI2R-e>74EgL`KS>?~}>w>3#36UQti&b<dQ8#CUY5>Btd$};1Sl{WslBGDf#-+xi&sP@<r%zy4XK$~39K>hXl}JtfGfblO3ukM|"
    "a+(xo#-Du9@f9{-ly1T=3xTo<EQ*1-<A3|=n}Vf^*H7A>`2_V_Rc<xsUxRUP!;T_0j9XxBdc8eof420mEZ?5dyIky24t(fKjDNC!"
    "_R+$y2$E6&0O+rHqG$D|0$<*+H}N!i@n*;M2><{9;F<LQ;T8x0000000KSyvOQdfj+ny=~03VxMSGebnpS7j>&o4_J{k*A}=dI0e"
    "bTx?C@%%p=2CW!~WBU1bVet{?bAc<7K9^s=er>(q^4G60e*WTT_k`!O)=#keZ1rEUx>I^OCT>pgwm;m@o$}J@+I?DPmZ|>%00000"
    ";H%RA4}9&?ZT<G&{a*n900000004kLr+lVB{cM5!pL>P&-b}Q7r%<_kI-2Hw%g=n57y!T*^4`s@;gn%xtUEI~RnJ+JN&o-=z#hi$"
    "qHFI{`j;QyUyN|_{_ffT<gc`Q{|`pg_sT5}8I#=#^~|gpOJ+Ez%%ss0)w=J@Cill>e>|P{HZ^$2p83ztU@vn%NcneU<d)U%gahB1"
    "3Mb#Xd<#SMk_+AMgeI79Z#dP8+sLTjg!S*l<=dDHcf_0T%vi{$$?TVsl@Pz$H!lmN&8&pK+QH$fj(xQWbg&K64V0>3J=f3%xKmq="
    "rqd0NcA+o1|MAqber<JUg*YXIaJ|d==Dhd*@4bU5MoP0k{S&%0aYQ{cJ+iyfuSmGT3Apt7d-Bh9BK^Od<spdQ-hR6P@;4q2A^sU2"
    "AK{DqN3Q0mZdxyQ_kV63!TNHk+XVgo-l}(54uq8pGF$s9<L}EK+n(fOUc|Yxepspm$~vR?AI*b0Bc%2Ja!#v1X|+tdd^4^5+zBT1"
    "R<ckP)f*U==I^9L9>&MMi<<9!Kf~H}__fb#A$+cjAx}x=$K;2Z<LmxAR6b7r2R_doUQ-hnKmXy)dq!O`3Us0TyJw@u>)ThpZYz%;"
    "-+ptXyl4Au;rKh09$_)}gr)U=-1H9*i1rPqyUu;U^#K3?0000000000000000000000000000000000000000000000000!qOd{?"
    "0RR91^ZthZ1N|ca00000Jd6AF000000000=gXf+6hIbPH0Qg{DVV2_q;H%O>3IG5A0GsGf0{{R39>N_<00000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000000000000DK9_%Iqim)4PBA%gFEm0000000000000000000000000000000000000000"
    "000000000000000000000000000000000000Kl9C000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000001z5X1oh000000000000000000000000000000000000000000000000000000000000000000000000000"
    "002o6!v6yz_Un%"
)

_cached_table: bytes | None = None


def get_unicode_class_table() -> bytes:
    """The 0x110000-byte lookup table mapping every Unicode scalar value to its class and NFC quick-check bits."""
    global _cached_table
    if _cached_table is None:
        _cached_table = zlib.decompress(base64.b85decode(_TABLE_B85))
    return _cached_table
