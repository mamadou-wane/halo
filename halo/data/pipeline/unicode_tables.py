"""Compressed Unicode character-class and UAX #15 NFC quick-check lookup tables matching ``tokenizers``."""

import base64
import zlib

# Class nibble (low 4 bits): 0=other, 1=space, 2=N, 3=M, 4=Lu, 5=Ll, 6=Lt, 7=Lm, 8=Lo.
# High flags:
#   0x80: NFC_QC != Yes (changes alone, can compose as second char, or unassigned in Python unicodedata).
#   0x40: ccc > 0 and NFC_QC == Yes.
#   0x20: unassigned in Python 3.12 unicodedata (must delegate NFC to Rust tokenizers normalizer).
#   0x10: canonically decomposable starter (NFD(cp) != cp and NFC(cp) == cp).
C_OTHER = 0
C_SPACE = 1
C_NUM = 2
C_MARK = 3
C_LU = 4
C_LL = 5
C_LT = 6
C_LM = 7
C_LO = 8
FLAG_DECOMPOSABLE = 0x10
FLAG_UNASSIGNED_PY = 0x20
FLAG_CCC_NONZERO = 0x40
FLAG_NFC_UNSAFE = 0x80

_TABLE_B85 = (
    "c-rmV>2ljRf&gH)C9U|=Rd&z#efVOTQctZP1GVX{<T01veIJtS*v|JU)<uc{0T2L>5J^(`BT7bwUp+LcFOIXy>8DxqflP*<HZe%z"
    "Pao14m*lx{e6CgRlJfO<`m<2IwC|Er_33%=IG&#Wd|vwYRK7pe6Y5FLo2eyCd{_PIbc~CLPx)VbYCjZj${>oFPUXk?2d6a7lje^9"
    "b1MH01DS}?pT%s)<J4MC#kvS=u;4QL%9s{$DWg<8?jc>6b{>gkV)(h${py^YN9F4hWtUQxUE(8ujjETdo)+INOe`F-6)}zeH#wd{"
    "IOl8g?HF>&<MX$?u!j6m<ZoZ7Uh`>1k)2aajT!R%d^(+uGmj$YPDzz_ajD1W_)>=O+y?tRy-~Np&Bdaa@@EyJnOM~2Dn61j;SR^s"
    "RgdnX^4PWIwqN%9Ww;-MJ&$nQB+uTp>TgsV<^>^t%GO<qVi#YNOJ0EU1Wd9}N$1s*V@QqR_RtBYtaa0uXm+9J_HEW~6753z?L|IQ"
    "dS5T;C~hxF+N?qOdOpV_%B5)=pCTpF{@RCRErJW#vY7a{IkeKy(_5d7QLpOE5VDvfbF-e?`I}Fp@)DLp%jXV*@;5tw6_HRC&hK^D"
    "o0I4~mo3TSwp1kPwu08YzEpW~>E=t6FD<PW`dW$e^?FU`an^=5h04Flt+#otQZa-}dMU#VA^tr*WliC@#HZKSP=wzvC3S3K;m_hP"
    ">+s9$Sr7lU_!q+uRp@2-`TECqRSe>~hu2XlEmHf?se!udUj(ume)TplzD@dv@-J?J{mml`*T1R!(#|jUrGFECH~pWA^sm?HQm219"
    "3csp>Ith@r>0d7YrF<KTutI32^rKc}bCv$_`Kbs$?d1PdEzx$|lREj^4PYVp$KQ9-KVQmITvEOM*`<tcI!^z(*=dp^|5>s#{BHg~"
    "9WF8ar>A`VoA57}I`hZj=U;SFrnmhsg+EopHThqsf0|Tv+@-CQ`{8#ALK$SQ{C6`qT}_D47S=k;FI9YEj^v5*bQ$J<T;rs_f$VIG"
    "%GRi;-t&B{D&Ip@?Ijai+On#gFQt6wPHMw1+QM>%bEv}at!dNfECoNa-&u8kl833R%Zf*?C_ArB<X<PAYOhsf$~}g>)Rr+W`btUF"
    "&XuL<QWvT6-QcNwb16PFt#MX&UwUoxw&dU3_;q6tcXWzPXIQPY{gvvq_^T_5&ZMcnO};^QTZ-6nZtQLs`%&?E$8KhFuJ)hb)a#Tx"
    "E#}&Vy@gOWpxsS&NA<FG{%zreJFUk}DH7_PsJV({V*49zzQ;FFZzoL!4sUN_ck_>>xx-y|smqP9w>LVq{MffxY990Howjvq`fU3e"
    "$`0Qx-LFB5IUzd~hdN_hoQ-?l!_S@mLTqmj!|7Z0ysxYs+vRWB1<%r}(`z>H_2q?b$~OB;-41Y(hFg!q)cw`#@_%{$(VpJK(Y>+R"
    "eVbx^lk1v?PLgGlMYK6$mTfGb=ekWC9K9JIgWIX>mcBHPG<{hwie)!A-@(eC^5?9R1>@c9@uAgjAAR-kQzy~ltUHePbz|I1{O+;e"
    "E9;xA&YEFoW^4TFb2UwG{O^DE_IHYzhdVo?1Ad3jfyAt?O49t>a)a4(Ug~_C{<7{ATy~=^=K<gUQJ$MUou<#m-se%C&#BJ~*XNJR"
    "Pa%|_LYSVuK7V*FAEWvI+kLe2|Esd;b10Vg*T0hgCdp&<`LF!*<750(EHzFK)#obwzn&kzeJet&=l_<3|NQ5V+G0CVP5vX<=a1oW"
    "iHCDtN0#;apuP;f!o8&h8`S5cgZo*hy_skslBB3Y@~7qu{Hge=a|y#S`78eYm47ZzcE?KO6zi^Pj$?f}!)bCiZ^iM{IbPPT*yH1P"
    "WgnN*;_>k@xx!=h^f){Haq-8G3$yelJU$jNtpDn@?0#NZz1{2A{^s$@)Tw;?mi)$M`%i20Jlx>EtMDFS!1ZNOnS}fKs4ez-uQt3}"
    "T=t$h*n2H!ePL_)IMx@kRy(-eD@Wh%QC(>q-xgP3HXWCTt=H#;@;9gJk3Ux3q4S`Zl&u}09AAC1?{#hee`j$y->KU;d;Q^iYy;cE"
    "|B~JHFr2H{K|iMt>s^(qyi~{S@-NQm-~zyxnMZSIHO}+W`!{#BLA-`1kJrD`<ZYH8uW8L!<=?wcD!kn_p7r&Q{T|?klUln<!_MD_"
    "t-aD_uAP0^-MwCY<-2lH8UO$Q007`)asCGY00000000000000000000007_<I!glJon1d3>+JZJvsGL*j;TcNq{+nnfZLHaJA)E;"
    ">>G(W%?^h{(iwgDyfpXuoMrb}vxm+ow*3M#H_mab95%W$mh_EdQJ*^lW1l*sUsnO83t^O_XCEiV%r3wB`|p2ZeuVr{eEjF{$q|6_"
    "mCD08pHEfV9P+=celz6|#YD;SU$>*KhP^}QHoED5IPCxZVIVuSx!LA)HNf^r6Nfmq@S$72S3)dC%ia*BtUKKDT74IPuyggZUSR!d"
    "@Z4YjD!zyF<o2BI8P2$$<lXxA(9RM<H~gvli=W%%KU|adSz2Uam5upJmd*`zT~uh}a-0|aZWh%!F?^jFfBm#wQHeC4&SjZD-Pw+u"
    "OX6w|w~rS900000000000N}3r7d6jaNgl5G?=}FyZzur(00000_+nn^NYmFeKDA#|pVRJ_*9+nO)@9rIuj)2>qpym0ui0yR)5`wB"
    "tLN}q{c95N&5eri_`Zj{lW~1=`z?^KzIAeOI(MzS4`V;Pm+G)s4ey@1p-K&N-!<WXlp-3_YY@@){+QJl$64j{h5LU_m5P10)<2)u"
    "vwiLcroH=Vhf!Toee5l4A)M*&!b<5~uYZ5--NuV#2%&ph)D60qO*~v{w22g7g<;K}yyf*A*{{F;WLxRJ{-V}wIUiS--`**AX6EL;"
    "(GNSyb5WIUm_H<2SGlRvA9^ufb=>HV_aokwnZx@PZ;9*H`z-INe{QL-x|?S=n!{+fuifYmS0%Ks`2v4lL1*zkZO452jnj8-`zuEo"
    "2<Oe(S?^f?=C8X-LMZFz`TvfPtlU+<X*f5g^Pm>EseK96Vi&@1+xfNb!<)8$D+v>0KW@|ZbwlFa;X`#l|3h}j>dxL;!(6pr*)U^<"
    "d!;LlYqHk(ZcV>rxw&ofd)N=Yb)cHHc5ANS%unwmWOqfcEdTG;|GqN(<9<`eZ}#XV=+@ras3NLz;{O`4W&QE<?@9TL-=py3pGjZ$"
    "`tr41sT~C@%ZmNgVF-f`%?{tQmGOl-)#UQ_(m6oVR5Dw)xB95c4cqHN-LST`UNs2IXgHXxQ>`v%cou)!2A|D`|B^ojUv$IGE>)O^"
    "PVai5KAYKovu#66UCKb8o{DjRLVq{DyGC28ll&LAq<=r<n*(`S9O0!qo>3CN4|6-dv+)h<0cTltoG_33;V$h@)&C6hak*~1sZK&="
    "llfl^X4E}=HQS{h9`(wLPF*ZQ(Sv$=%8EX5bZH|SCslPreLS^ad)0eoc{TQP<NjRu`Mnmt=M`Bf-$g&a_p8JF`@6UQgVDD-rLcGW"
    "G$h$-$6#;JmnPiH)6=Eg9Aocqu6_RKu3P<B;HtW4=FnbU^6uUL8x6gdbZfJ5`Y)cT+82H|*sQJ(=KEu<E7!lQ90udM4G-ad_Ww$M"
    "{brvf?-9RSk4rAMe%+eC^I@S8EH}V#c#5SXFNTM-==_AYs(*H$7d*5zMA<(`7Mti!rfx0<<p6|f_jF-4vAn}=HA~#M#<j-1_g5Dy"
    "r%zzl!QNi|I7rX1E0aRg{T!s-`iZl(Y&lE{GviO*Y5NMBPf9o87l+M?CNNe5bKC#+#n-DD%5?pt{h3eDzLoV>v;Q?1_crXPV#Bxx"
    "*5=puw^^Sp$5)mw&*+^lb}9!x^eM()d3^TX!mtXGQvd)sUh#(B>Ub*f<qeM}9wtxT>^MIG0002ICCC482?PKD00000U&`_+((fbN"
    "?kWWUADc^8xaEqUwYmEDFH7!yzp0t~t<6We9K`JU@;@8~Ee^ynegC_#c#HG7z|}~f%a0#Fwq9@f<3||ZfAO<>gZs1Acd+|x?O$Bn"
    "Aw68DicWmnAMWQydF^!W-YqlBwEqAA0002+RXP3-eC^t8{qo=aKLG#$000000DxboxTipUZ-M-uYlZe+OtgHZP%(cx`p)&1pZO{="
    "0Dv##y}Mh(Z-$+*?!@F!-e*xR0RR91dl<iquDy5ZU%q{R9O2~s-Ln44Z)x}XUzt$fN|$QLnCueO6SHP4nc<)^lSXrt%f7Lg+@6;G"
    "@pRtX)Zig|roVLodzkY<>c4A7Zdv_JxZ*cc;pDN)V;IVpT<HELG{J;h!zmZsCPw`xtpBE(zfH+-L%R9RjD>QV%>F1@3Gu7_^0ZLf"
    "%u4vJT{&FUbw6za9mHX}gHm>^=Q`Q|H)@;Fbh_iw&h#bMzuNVzUt8Ttq539-aK6cUbl!XY_g=wNB}%hC{T;eAu|>UQeq=Z0U(C3{"
    "4!HdKeag>yBLBaf<spc_fB)$O$nUs4gz9OyeS|OaAGw;Xy6L^#eEf6k2-c@l-6!ZD?=6omD}k_bLT2l+%Ifdom&GUfm?v>=Y#){y"
    "fuhZb|D$=(W`wl<U(RXyl$P_f^EclWpF6>X-a;0dqB??MY5GoT<Y9X3JE{5J*E6i0hhO`=7Q*K`8S*B%e4p|#vwhuuh04b%|G?+D"
    "!fWcw#m~PudT-HIi~?P#|89xYczOHk*KPIj{rhjWl=tkvEo^^R<wsa7Jz;72A2<KQ9g=;+?yh|waDD&)00000000000000000000"
    "00000000000000000000000000001hk0`8=LI3~&z`Wn#_<`di000000K65~>j3}&000006bAP@`3dhP008j8yuvKo2f$b504V?f"
    "003;_cp3lz0B{$sSONe500000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000000000000000007`iNLD7lv0uIVhu@3>4*&oF"
    "00000000000000000000000000000000000000000000000000000000000000000000000002YNdN!<00000000000000000000"
    "0000000000000000000000000000000000000000000000000000000APGSl0000000000000000000000000000000000000000"
    "000000000000000000000000000000000000001xBq97iS?b`-"
)

# Binary UAX #15 detail tables: <III (n_ccc, n_no, n_pairs), then u32[n_ccc] ((cp<<8)|ccc),
# u32[n_no] (NFC_QC==No code points), u64[n_pairs] ((a<<21)|b non-Hangul canonical composition pairs).
_NFC_DETAIL_B85 = (
    "c-lqVcYG7|<HzyOkv3`Cw4t<&E(nwjg_gZ7g|a~f1O<dRL2<CBBLafkuUl}%&2TSdC=qc0qU>4WfD+1H4iLfLi{3l^{qcOf?|pZl"
    "yIgX2x%Bbq0+%ttIAcB}qsC>T7AnDoIK;yZ4-()-B9h=kGE(42Wu&4C(va>lWmR3Kq#CND1~QnJ=`uUBn9fEHYN8ebF0-yS>M)&)"
    "x~PZx%xi##OgBPfG(l73p&6PZ9|dTEmM&wpLTj`^TeM?-dvriYbmBF3Mi*R#LUctDx}m$voGvDNux?NELT`E>^hG~<e+*#y8eEHk"
    "^g$Sm>oA0QLpkQ_nZ5zT=)+y+$OxA?dLu?MJ&FwCCZ=y@`7O8=x8Zh-#u(gzJ24h_;cnc6doerCMCagP%*DJoQ}Rr_i9U<x@H}3K"
    "HzhBUFX3g(k2iZ4Fz*$nU&U*99d96vH(B-;-o`t47w_SHmMz30rWcb-@B!QUFy54Y#PrAUCh?Palk{o4@qHF=l0T0(DPP1J|CjNm"
    "@>lUDb!oh*@^!pPTZZNFCVfS`sk$=WRQo30R9_WuYJ3-OGFG#lHEjO}*8Pd;%5KgrR6!cjQ5Drt-EC^taGP2gZWG9Ko2<TWlikm4"
    "a{4oW0Q0YA{xxn>`&zfDGm!NMVX&Le2Sb=1itBL$hG97KN02vSB-5kZCU+du+pz;Xu?xGg2PN1C8~bs9F$c*~97Y-aD0vLWnLgn*"
    "byGbin(yI!C0n2+)2+zXXv1_{v_pG(2eKnNG2NN$LSBVJbfp)O-N^1_G1-IcN%kUpqYsYZI8NXsPT@4pu-;kn9C?YXmcaXo8puEv"
    "vXO(DsD%J(qYiRW5B1RijnEiP&=h$Ioc9=p;q;fu`B;Eg=&#~6ypA`p4(ss?HsDv*`wbhh37fHn`CG9K+pz;Xu?xGg2POC&d$A8T"
    "_A~Y%S&BnUN6Et|WBLer6vuF!egY?PD#2u(PB7VL5=_onmYu^N_>*OSk$>Yn(--g$(--kCF5xo%OE8{JUgPcW<^JF`B?HMp80<Bk"
    "mCWD3^kt?yC9+N;^T-WkrzAQyBr)w{+Ghq|=QG2H_*jR&0UeW#w-fqfU9uV7F2#&)pJKcnQq0(1=#4(;n_{MXjb$ubo?>SFjI~&Y"
    "^(ow!{oI$)8g2b%XM4YSXuRLdn&3BcCXq8R6ZheMg#0Et3$y*kJBOT$d5rzhZ#-=)8*h7bsBB7}tjsl(#x;adX~vsg-FT~_6*gDr"
    "^Qmr17u7I(+h=f&XK;>_)iZfLnZ_H;G||bJf~lB>>6n3;xR3Q7BtOBY_za)p3+8``udozfV;PpSYz0;_{S8(jLjMk{nf@MYnEnAj"
    ";wSu!wai~fuE#IffL}9>r&X5mcF*EooMlSxBJajMxEJFv9uqK;^%i4EmhnW%vpC0e+iVlvh)vj>ZLF=?reqtoV+VF(7t3~I57Q<1"
    "9ec5lc{XDX;2=tI2vHnH8S9*2oj-6M7ZAzeSaVFtYVv!m!4LQmKjCMrW%)XCJ$}hCM>ph{?Y}bbw;Z!>Bl9+4GqzwWwqZMVU?+BA"
    "H};?ezhf`<!Nz_Zz(JJa5TZDYG91BC9K&&(z)76KX`I1XoWmdZGsl$um19c(#(7@ng&ec{ALd`oF-QKTUt;<)`5(D4!0QhfYcsYm"
    "y%pQA9Xpt}6T7gRz6T}PPd|hx(}x45q>Ma5KZ;}Y<2ZqnIK{HlIMtNInWo13U>?Vf{WySwD8(T}aTsMdf}=Qw<2ZqnIEB+VgR?k?"
    "Kkz61!rwTL3-|{Y@h>jnGXBdmyBp`5(kA()tZBa4o0o6wW@w&o66Rw;KIiLuCOQd|F$GgG4bw3LGjSj8$Ln|lr*Y;z<8?1I-lkZy"
    "kmJOD9Kb=8;t--Zj4~X-Q5?f@oWMz(!fBjY$aCEyp6ige$an`WGM>-L$Re)u#a!d~e6cC{f?SHP@hw*2yT!))7fviOnKdu+9d()S"
    "DAYkN>Y^U%Up6HT&=8H#7){U=c`R>+=1gC*tP;DD6`kU;qEj&q(=o$kl_V!xQ9s%xT2}i+tE5As<-Ll2i0LR<H`$8TLwz*Bk`ycY"
    "L5fv!377F7dibr9o_;IZ3%${Y-k0o0_QwERjcb@Ui=0i)As_Zz-X4`L?>Ib&WtA<@^2%1!q*_r6l~OHlOSDS0JQK+XxsGgI#qzYl"
    "kt&w=DA_U1@^nhGy#3Rx=<OJdF}MSFVl3{$IE=>xOvEI{6s2399_dzeWV+>D&Gh%=s;ZVJQkD0in&thfn&nwaHmPoT+t;u>9cozK"
    "&KZ`sONQm?M%rkVX?c5MKCa5PJViN{w>ygQ61vu6Kea6D^qrP<24`^&f81$B^T%4z0<=I&v_fmN8Ed&u-)p(g+-q5{ue5gFw#nLg"
    "`zFg8jWM`mlXc*3=G}vPF%IJ~VUtxd6ZheMJb(ug!b6y~$%;OVxtNDX@F?>i!{baZ#u9vh4^gz)igrVH7@N-pmEb}g;^9UDyhub6"
    "d`LzL{HTmnR6!cjQ5Drt9W{`JY~-LOY9WBy$VFY$M*}oOBQ(a-$luTVh!$vxR%nej_~?KYJ&qGNiBkuxvg4&z*@;rC<YXzG+*oFn"
    "Y{F)2!B%X;_A-wBh!rhH5A;MY^gd#F`W&(NnPvEyW%!9@_=#mE;Q`FU^<HCcz%UHQ2;7K~7=;r2j(upEXiOX2fMFPpkr<K07<BU+"
    "(;ovd6eDm4CSo$CU>Y96b9fDJ;eC97Wf)(J^)VS!F&#5;KUUydti^h4!5$pMF`UFHT);(Kf(aO7p?+;+8lwps<uZ+u#w@?Ua#Vr~"
    "afpW-9wfkvL?pq7WTe24%1A{Oq#+$uQ4Q5m0~yFf7P66pny7^UYNHNvQ5W@49}UnDjnEiP&=h%ShUUme0a~CXTA?-Cpe@>=JvyKx"
    "I-xVV;3^cND~iw!-BFAl=!stFjXvm$e&~+@xEj~sS`5S>490aBf}yw`H((fsV+3x*NQ^=dH{oX7f?IJLZpUbh!5z30V{sSm#yz+f"
    "<1ii*FcFh58B;J7(=Z(~FcbITemsB&5yC^5h1r;chcOrP@CY8oV|W}-;7L4%r|~~LgJ<y^p2rJ#5ij9o%*O(}f>-exUdI~<<4wGU"
    "xA6|%#d~-k3$X}`u>>FBLwtmf@d-Y~XZRdn;7fdkrT7}lupBF}65rrktU?6eVKu(T8vKAC@e_W=TCBr*{DKYm6~AF4HeoZiU@Nv^"
    "J9c0vc40U6paj2TFZRL4ejLC-l;RMgIE*qJ!BHH;ah$+OoWg0G!C9QcANUi0;cuMB1^k1H_!pOO8UMlj!}X6!a3K!yaKnQHc#()C"
    "_>hdssDi4fhU%z+3}hk;*~mdn1W*U{P#=xa1Wl2LW@wIl6rcrKq7_=B4cej|+M@$Hq7yo!3$8*Tx}pf(&>h9-fu87v-spqA=!gCo"
    "fU9v0uEjtM!eCs7AsCA5aRY{7I7Z+`jKnAeaT9LFEw~l8;dYG17~Fw7F&1~>Zj8ftOu$4;!emUrR7}Hk%)m_Chx_pW9z+NaVHRd%"
    "4j#r_%)=vi6p!I?Jb@?i6rRTa@C=^Cb9f#v;6=QImoXm;@CshVYj_=RAdENh7T(4?co*;CeJsQxEXERifDiEzKE@~b6rbU9e1R|V"
    "6_(;_EW>iFz)F0BZ?Osye23Ne9&7Lee#B4s8Edf)>+uUV;8*;Hjo5_E*n+LthV9sao!E8de7?x{78;`onj#O)&>Z<FKnt`)E3`%%"
    "v_pGzKu2^!7Zjo^x}iIIpeK5vH~OG2`k_AtVB{vtj6x7M;bz=|Td@Kw@eRJkDnww;S27kV!G$=)!wnA-;6);m;6pM};74Voq6*TG"
    "j;g4J>ZpMXWFiaM$U#liLIAZ<2f3(=dZ>>EXoyB=j3#J`JTyad<f8yB&=RfC8g0-P?a&?_&=H-`8C`G{3egos=!WhnMi2BvFZ4zq"
    "^hH1P#{gW7Yj7<FVh{%7It;;3T#p+t48t)3H)144A&8rBGj74HxDB^sG{)c#+=;Qc3wPrl+>3D-j|rHFNtlc&n2Kqbjv1JV`*1%V"
    "z=H_kA<V*T%)!H$i+OkikK!>rjwkRWp2E}kAD+Rpcn;6w1-yut@G|CO0baqYcnz=P4TSL~-oo2>2k+uNypM%ggvD5b5AY#A!pHao"
    "pW-uojxX>fzQR&`jb&Jl6<CRH@GVv$g72^z-(wAaz>oL|KVvP{VLg7q2K<WOuo0WE8C$Rw+prxwuoJtm8+%ZK-?10_U}HZH;2=tI"
    "2vHnH8IIs6j^Q{?;3Q7rG|u2G&fyRIiNEkS&f^09!A1OwOSp{xU@ma|qY_+*Lp<E@AOT(^A_+buBL#j`Mk=Zx4e6+gYN(DH$Ur8t"
    "kc}MFL@fkR8+DM2x~PZxXn=-jgvMxsrpQAxG)F!P&;l*d3a!xwZP5<x(E%ON37ydeSD_GHQG{;jj$-scPxL}>^g&<rLw^jw)wl-N"
    "Vju=#Fs{Q848`@h0mCpHBXA=|Vibb72{+>w+=|<9J4Ry+?!cWGi@R_)?!mnnhw+$ziI{}Rn1ZR8hUu7rnYa)4;{iN~5FWxT%*Gr%"
    "jJcSHNAM^f!{c}YPvR*&jsM{pJd5Y>JYK+ycnL3KJ{I5=yo%TGI^IASZ{jVyjd$=a-oyJ?h(%b8CHMdz;v;;FPw*)|!{_({U*an)"
    "#n)Jd<ye80_y*r%6(aZ!tMNV7;0OGOpYSu*Vjb4w7i_?<_zfGe37fG6Td@t>u>(7?3%jugCHNhCu@5%(;{Xn#6o(MSVU*zrj^Y@O"
    ";{;CP6i(v|&f*;Yz@PXFf8#tZ;2&JXzqo|U_z&hEu76a53vq~t8y+OUi$o;Bhh(I{kIG0z6{H~@RZ$JqQ3DysL>97<1LF!L@Jqv3"
    "%1TO?GC`TBY~Tu(r*VZfF0653tsmC%fLGh~YP()-&+BYI;&s-uwVti@Y%RC7zOD7biP~SH_Lr#rX?`F{`}L{&v|pc&$EW@KbUZ#C"
    "k5AjzxUj~BwSHL31IgNMvbLM7?Ir7Yl65><&(?ajmfKq2)_UO-?Jq_9OVR!`Kj7E)%QH^zf1F;oTivbRP`zQr@dx$!1a&+?eNImI"
    "sC(3X>b{B|QV;o@{f4#wu=XF;{=?c{SlbKh^@R0$!rER~+l#%wwqB2|?b+I%t?k*`o~_Tx*7;{^ywUk$^!~=qE9diwQ;$=3tGm@3"
    "sy9^kRGg=Uu}s$a;Z^E$4e5LhX?aM?o$gcjsarbFEu9|?)ElV#)P3r4I^W}Tp19TB>PhNJ73W!@&i}#`XS+^spzc%msdGMP{h-df"
    "psuH&#s@V%sPRFKk1Y>rc}UAcTJCh0u1A;7<2dy=b+@`(JyAVTJxM)Dy`g%;itEJI>$TOL>%P+eUoS~|KVs>3K3}JM)P3qc^(?)w"
    "S$bcywBIc4*Qe{tr|Zk7^Tnt0$EWc=jrVE1ui||OWhrav{K-<*()*XCtmWJvoNm+^S3{ZYWTd;!6J<opBiVW#dcAh+`qt|U>ioBL"
    "{@Xh53OhR)?5uHZ^!^M~#_nsnuh_aT#_r=0Ef3dFX6w9HkEk0Rw<$j^zus5B-q%$1RCT}Z8-Cq4Qq@z{{rVjI`W#Z#Q`P-CPQQ*b"
    "RXtVRuj|9F>myY?Ro$=8(XY=jRXtU`zOIk@x<2abdZ=G<eHgv(CU&3EeJ%F=6V`n#tov*vQ(05jje5AI?uTBbKDS7*&I6@${>SNh"
    ";C-&D?~@7oT$HvlFi~9@o}~Gcb^T1&bv04nPqF1ww7$|-2Bzx%5*s&F<ECjnEsyoUbnRz`v!0WDKhDy)S=yd@B&79cJL{R*&iy1f"
    "$H`bX^R%70+Rj{UM?LbGwxji&_1VrN&gUI^N}u~v&iu$M<y>uF-DrD8ug_?CSj%JkH?QdZP)1_Mqvf``J=gjCoa2bo>q<~hsOS;("
    "NNo9Q+P*UUu<}t|*K?GQIP;yJpq`|jRI%LFayz!Zwihhl-XOQV=1LB(NVE1zURTiz*E$*A?POr5=9l+QUQ^F<vc8kS^8D6ox4V)%"
    "ltYs2F;}vSa;S1gQsIR1^^+pgoV2Go^PN7#7kT7LZu8kMIT?BRN^V!KR&MhZ&M)77a%7>Cc6km}UzZ$MaV39Ku1gM;=RWmjmBVp7"
    "MVr=H;h?KLZDrslCxgncGH|n#g`=GeDI-c-SvclO*3<o>p6(ZXf9d{FSl)BhbJYvf3)H#ZbpN%popB+J4{3Zz<3k!B()f_>Pa)l("
    "oSvtir*2$@b({>=(e<QsdY<lYdAh&ltLIldN19?imlZp&E27sI(f!cYb7$<i(CGf>+)s1WbJY{n6Vw~1H&Ab;-b_7T-xv86&-ZqQ"
    "GDpXu=eMBt7u5coUZ7r3u{@;Zq1gTTN0;;Z%d<es3$#2>J+I<<F|7TC^?ec6@rJeiu(lst9?|lMmPfQaqSqJE{vz66MEk4wzRpzE"
    ")cqn;SyRs+jdUMvq~{f7tQ$Q~niPF5iAwcCb?5suS3Osq=Z^Kx`x9L6yg$zJ0xkFG`_-fG*Ie~nb++3?%ax|7zF(Dvzqp*`%8<4f"
    "()L2yp3@7|3)J(}^VI9=`@gQf|MS)J)$`QzDt^bAJblmQ>HAF?%+v2iJugS}dLnu~PB(hqHG1B))GhS{^#pZ~x<@@%J-1@H(Q~lT"
    "^Rm+u)IEBB@aXxWlAe<*={Y%9Jy*Rzy`ZAUuEUU??`>s3+qauL;{&?yIQKQLy0_x@YoYF2h1t5#)KF$S>p9)4?oxND^Sf}X%lTbU"
    "o@^(e>o}n8D4p(A_o}<pUFvRa&#mp{>OPjM`<PeVtL{>FRs3C{Q1_L>9PK|tnWOz@D08&`3}udvXNQibJiWSad3E2)RnM*Hwz~72"
    "=vDVt{B8{Cx(~&!^Gsz;XFaET)m`c?^-8YLF6Z@xcRBB`X{GbLm7b@RPWP&N)m`c?^<4GbiXPT^>s&`(b#KLWWw+M#)kfDxYwfp<"
    "j<dD)+eUwXX|4UX(fiU``_=f0zaQy559mC1x>wz+?oxNDr|Ee(UCHaPUC#Dwy+2B)7pWJir|J1TUCH?U8oyuTl};~GFH%p_b9lOv"
    "@dq^ifW|AGo~GXc=}Oi=sPzwOeWlaW^n9PLWc^aDU#j($PA^g~Qcu(GjdUgB4{7`%jaNFoNWDlsO}``3l~?{fN#mm$uXK8mdXajX"
    "e!rwE8Gl&g4{N;A=|$>A>S_AjlCETYnZ}oCywd4u`aPAdWc?#r|A^LCIz3Ilhtid-e^l!q)%r@O7pWJir|Wka>mSp4$F%&Ij(@t2"
    "f4a7RT-!gc?JJ#Lq+X<+rr(3<O2(hi_!Anhbb66`k-Dk4E@J0r>^zEnp0W2ecKpukEY@{Wtm~xMRj3RqL&~r+qO_IHbyBSBgz?It"
    "GNcSEBT8H8oX5pFj~TBFDnrV!GNQDV&Usv{^O*6<pfaQkD<eu<>3j~w`WzUq3@Ss)uri{wmCol-tj~e*%Ahi&3@al_`-Hylrs(ep"
    "Q}lV9)b`Xv<>y0DMUVWYaT7F7*SnL&$|C(;g7Mm(9UHIhRrK@D`4hWO+1gI*K4SmvoOezZDcw4+;wsKB=kFLr>P6~q-4Eg_?hCPu"
    "{O4@f$s(m&=Vx5SdFuR~gX=@ruaiYuUZmx2U7v9k*Qt}NuU_$foYMQN^FI=M-LZbzc|T(J73X>^R<?7Q7IEcSs0=Ah2X$qkGFYhP"
    "UDadR-N~>r)Kl|&X};3*R`)pj5A;*l{E+5Hl%d#iW#IsAR~b>-%EGI)Tv>RHx-z1)m4$=#x~_9FpbRQQ+D=#*7^rcv9HRA=A!WEc"
    "=jR8#?(z&PZDk<Q$)GZ<w3UG*Emww>wld&zGNg<sO|sT2&jrf)`GqM?carU?ht-YW=}xj=^`LqrLF3Z2ysEm=RtBnRxiYM@m4WJ7"
    "t_&+}WuS(ROBqp`46T=;<5Dlo)Ny5Md+K3zlcnRz(tg#0>XCG9H%IH&)ay_dD#Nv|<nqe3)9RGxP0BaZuVjPN+V!36TAp3f_K&%e"
    "LzT<ZYrk|QKT&?8{J5&M)XCcAnV<1y{ao_@0EqFEBm"
)

_cached_table: bytes | None = None
_cached_nfc_detail: bytes | None = None


def get_unicode_class_table() -> bytes:
    """The 0x110000-byte lookup table mapping every Unicode scalar value to its class and NFC quick-check bits."""
    global _cached_table
    if _cached_table is None:
        _cached_table = zlib.decompress(base64.b85decode(_TABLE_B85))
    return _cached_table


def get_nfc_detail_tables() -> bytes:
    """The packed binary UAX #15 CCC, NFC_QC=No, and canonical composition pair tables for exact NFC quick-check."""
    global _cached_nfc_detail
    if _cached_nfc_detail is None:
        _cached_nfc_detail = zlib.decompress(base64.b85decode(_NFC_DETAIL_B85))
    return _cached_nfc_detail
