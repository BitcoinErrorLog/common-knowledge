# SPDX-License-Identifier: Apache-2.0
"""AST-winnowing decontamination and unified-budget four-view SCRUB-01..SCRUB-08 leakage scanner."""

from __future__ import annotations

import ast, base64, difflib, hashlib, io, keyword, re, time, tokenize, unicodedata, urllib.parse, zlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3

from ck_core.jcs import canonicalize_jcs
from ck_core.spdx import SpdxError, evaluate_spdx
from ck_eval.sandbox import SandboxSecurityError, open_regular_nofollow

DEFAULT_WINNOW_K, DEFAULT_WINNOW_W = 5, 4
DEFAULT_AST_JACCARD_THRESHOLD, DEFAULT_SHINGLE_K, DEFAULT_SHINGLE_JACCARD_THRESHOLD = 0.20, 5, 0.15
DEFAULT_SHORT_SNIPPET_MIN_TOKENS, MIN_SUBSEQ_FLOOR, MIN_STRUCTURAL_DIVERSITY = 18, 18, 3
MAX_DECODE_DEPTH, MAX_EXPANDED_BYTES, MAX_AST_INPUT_BYTES, MAX_AST_INPUT_LINES = 3, 2 * 1024 * 1024, 1_048_576, 25_000
MAX_AST_NODES, MAX_AST_DEPTH, MAX_FOLDED_STR_LEN, MAX_CPU_MS = 50_000, 128, 8_192, 500
TESTNET_KNOWN_PUBKEY = "8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo"

# UCD 16.0.0 provenance-pinned Default_Ignorable_Code_Point & NFKC delta tables.
UCD_16_VERSION = "16.0.0"
UCD_16_DERIVED_CORE_PROPERTIES_SHA256 = "39d35161f2954497f69e08bdb9e701493f476a3d30222de20028feda36c1dabd"
UCD_16_UNICODE_DATA_SHA256 = "ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f"
UNICODE_16_DEFAULT_IGNORABLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160), (0x17B4, 0x17B5),
    (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164),
    (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)
UNICODE_16_NFKC_DELTA: dict[int, str] = {
    **{0x1CCD6 + i: chr(ord("A") + i) for i in range(26)},
    **{0x1CCF0 + i: chr(ord("0") + i) for i in range(10)},
}
_UNICODE_16_TRANS = str.maketrans(UNICODE_16_NFKC_DELTA)
_APPLY_UNICODE_16_NFKC_DELTA = tuple(int(x) for x in unicodedata.unidata_version.split(".")[:2]) < (16, 0)
UNICODE_16_TABLES_BLAKE3 = "20c41eec3171a6adb1996c60240fcda345e58d7879f1d0b2ad1250e649cf345e"

# Official 2,048-word BIP-39 English wordlist (zlib level=9 + base85, verified SHA-256).
BIP39_ENGLISH_SHA256 = "2f5eed53a4727b4bf8880d8f3f199efc90e58503646d9ff8eff3a2ed3b24dbda"
_BIP39_ZLIB_B85 = (
    'c-k$S*_Ny-5JcbWFC9?nQt&dAUH$bpc5qg&ibO?(B*_VSny0kp^qS^)#`YCGgCO??ekj+FxTv|zkXEL}*S)MFy{gW#gjykSb>(HrebDjvh=Hc`Sde>daZ%yF9t(F%_RG|7k-jV~7qE<0Tc6I?v`)8btSi5`xHz7#KWb3qieNv%&y<z`jgV0C%on$9iUpGC`c@|Tvrkc<+yg)QyqBQz5hgv0*UN9ja_6FFvBI5mD!PBp'
    '9bEE})w?tB{ER_uom`*c3+6|7Wjc7~#LM?F35(jNLd}8}^o{eGz8cLnwa^RnFQ#2I4>Uh7u~Xej)A^;vv>Y%hEzvzsJME;MKBm2>`4lf$m)^dW)X3t38JcoC{6c+9T1aVv#{W9Ceq%r&l79EZ=<a;xovS-c1wyO$T`VSdiE6Vf2jKbD5CPgOJ1xSsaxs8%(eHApv7%0Kr_g<9U}UAlkFVe#-!3g|7Ln4TE3_w<_iL*B'
    '?!c2;Cr^H@!RUIm_Dc=bc3kR5JI>H_*|NIQ+O)hOfey45TVHwhPr&;>VeBh%)prY-XQ4N<y|)bXOO-yMScE=#nbr(Nw4Ui5z+%*3pHMU1dA2TQJ#Rfywcl7@^E7`2%Mnhst%5#1PpjITr(M6(0zD&diHef3dAjDDMUws?De$I$;iOWrY|k*2>XinnrbhS{k7kWkQ#c2G7ED0boX=sISh%8ecMf3_Xw^{OX)+udG9-$3'
    'b2z=eMKxVQH64=MOks;$RX~iT?S{CEJR#81H`7F1z6*Vcl;0G5cSzhE3m2uS$v9p=nLD9oOn4cS2X#(-><kmnQ4sU#w$7Z5RZ{@<0MBlq!CuvRW<rE&A!~ikSwcPMYZhqn3cA|M`3>+HDH3{<3u{#bd7V*bb8ZOPJeJ&?fAv#)5-oSKcw!{;D@grfhN2e0@W(}Dj3rtMN@NmB+z(#&=Sr+R&(gMMr0|BJB`3d}`Ft5`'
    'T=e0Q$Jl3d{M=Ut*wwfi>{5-VWU0qf-|y!Pyn)k?)9P2mVKpYj&xd;1#}$l#FTKWOhWAR#W1{-k`1ki(rg>(Oh-&bQEzN><uOhzx1|->nOK@pXL2dyrNbP}3Fj4Opbef-J-b|l~rqb8<?tdS+WAl4=oBY|rZ*~>UwP4TSt#OJJS}hbSFN<G-n5a^l+pFEpQAG{s9lB7hg+2TAHY#?eYAht7mC3>+FF~eO^QUnH>W2&M'
    'y@XWZgv#A_B?>2Gbo;;#2{kFg>vn60b*4zJ;0?n?%eYyMYFW1I1{dB9!S^Lh0uT3Kb;?99h!3WkN63NjN`V>~Gb)n(t|UxKWI6hRT@g(*+>73hJN%6@Bo`fwg+;x@7XN4)2V;pJt*Pb2whC{c#O(`x07~d0p%lFE!>CTy!gAWsiEJCFbt!ab&PYqym6(&$T|FiKU|+$9Mmz6xWJ)XE3_H8$FHZwuMwXWCP^p(CZ(D%S'
    '?aW+cEsBMwsA?e=K#EdQO|{Fg;V+2Nw|toy`MNQtYMNPvuHDU~Ey^^C?sjNYNTdB!BkDzkRx)2tpNKkH&_Dui$rw}Prs0Cbprr+TP<r3(cu3Mm-0L2t>=;v@J2qUTRFmrAnc?}HWhoaF7RdS+*&28O$v0RaWilVj^qk<I8kX=<DPTKA0&N6MFDi|NRw8VY0=q%n1$lv#(Var~Qc6qnR{9bdSLwkR>1yehS9j^jHM{%4'
    'hvgViyU%(mcc8<Ke)Aj3ed#4;7Fri~5T^cbh4sSPR6|}`k`3w4rNaYTrd5i0l~=Y?l=!SR$m?*r*2x-qg&nIGzHdt4R>||qN?wD^ZGdRhA`7NVBwRCf1FkdVM2bXn8P#EBrQlkdv;-I1sI}3!9o99R{?Zvgu6SWuM53#w=pH2dPNLMbPbU&w@y<2+QVT|i7a-BY30p(e6wNLKzf$9#AaCGCF^Nh-c}2YBOAWzWwRBI-'
    'swnzH1d&>!Tx?0l>OMsj#R}Ezt*#dJ9iB)|RxNaf6L%|d(S#0J;~6gbb8EEEBa-F&QLw;^0Cl+XDh!cUVX!hXOR<VK6*_FV3b$D(7LBQeleF{k%*0PFzWXQnUb90Kk#6O^O69Cl3&1U(Nc5Ual4mi?aPn62O9ncUJ3_qTKd)X}!d=oQ!sxWRSQ(;^fE6_&o>lsix{(h`@ZR7JxFI;M^&!wFrK1H>lxs&~`jAt6+0|-q'
    '^-RkT-CpZgT3g=>6Cy2C-{k1alN2UEvLOye-%$$!m1GtK!%-7WSzdj>W%1$<>H#bWn>AwC_gAnF6QVtnaL#g>!nwMv*(>zm47=hGsM#y3sA&{F6P%Zv)95KKY5`3$6e4(RB2ro04Vb}jWgFgb-Dl?Moe6eCHEe|@@Lxni!!iiCIbyJAMkC67WiXO4#+EiqKu9}EK!i0I(qU-{>4)~y$qEaKw07|-X)q>;2KK#B5#7L2'
    '92bSRyiRm^OBy9?;Xix~p=K2yNI!a0{7fp+Ba*MFc1l-NtQ9)(x+0)27~CVtF+9@eaGXMuh1bxKW<SOZYel{(=2Mare$9tpX*am?>zH0-co`~~<-f9*t0|66_zl*PqGgG`aZE^;Xq=h<-{{87mS5k<2zB_q(NH46AHB_vUoAl`8`12x?lSt|5KRPLd;>o`+SfMWBa3J}0;&72=*mTuv<M}!8y=;ga{DqM!5cAk6-oRS'
    'Zls1lZ^WtFH0;1O(G0prh`fqKg4xZn=B7Zez?LmcHZ_|%)=_0!kVNxZ;HF|;0auF0xxox<nxXh{9aiFIM`x3j+#)7niz5KtqE?4+cl&TtZ~@J=nB0vB$2LK*kK1UuE&3e>6miox=|WfcGp?IG_AUOtwo`%T=2%Kdg_FUb3{iw}oL;#bzSeeTKgHt`x{8<9c6P;Zo5QIMK4<BzO^Q-qk(S(WqqfY5va=%_VVOXUd3h0K'
    'R$ma9Yy|me4z!nOr>)|!d6TQ)w(P}iP9toJvo`5abE$YJMau{sq5?fq7)3qQAP?!0+*uyuC2fwAgt)7ld=1^g?bv$aC%d`H&9%7Uq;K7mzE2LK9Bl83)PKJaJNG+%*yZKQFGg#K%>O7cl!zQ#i1pmA_(eZzH|kj8cKH)rD5%>}MVdd+D1M3*-z44;=?K6s?zvM31KJ~MbH`rnaYv)?LqPT@gR^m2)E<UoS1=7Anj*z0'
    '+1O9)pYXaXG|xtPM?!{pX1}eu+zF?51Y^(ZieT-`^v)FT4jvRC$!bla^%h@u=1{}MK8qVLU%tT%&<jV&LWWS#aJyq=;RiQB=ABO!@(8=aWI(}-kh^*D1jv`XLG`YXz1cg$qa{p3-9uB*%YC^R;)`Z_|6Z?SLVG#tQqZ*tE?E?a#qB_ODdLjbeGpA@r*Nl8$b=tcnBdEKl4E+_f<IRw!WW!UO$Rm={HPgh<{^1JhJ8GO'
    'mIrtRU)+MEU(wCDB0Puc38dW)wA~>_9<296x|WGK@;rkJzQ@5t2m%oCN{_Mr4g!`VC)df;xw+PK9N8x3uql)@jX>IBb;yyU*m;cFIuuqN$m!ALd4gD05gO3SR3rc;DS0ppiWXN_D82(1dY#SGFBy*)o?s*irWu-EPAd~6M&6PaNRY$G^^>b$YDE_9pvNoP_C?JZ{<0|gLlTUI6Un|gGMAzq;}D4?1U7G?@I_>}-_oz)'
    '7mW61R6ym4$ku5DF=0I*C#mU(t8j@NXnT=>NJ=F)eBPLTf-C)Wzj}=p@nnUW41fx9!G)yAsZ$BJM8=DRg%BG}(T0hW40v?-7f7E9S@0R<PxMEIrH=*1))Riq<2c=cTD5ppOa1;JK0hN>^)s<zMEL#vy?!LR7*5dyp3?C@;gLA}<XJzh*dLsV9|;FSg<JGPmPyE@{t$crbZ4nWqS*LD0>MfAw_J^><otTGrUkb^#<4@c'
    'uQy46x1>YA<m*H^?Q*w8HUDq%S-*v~@@B|y@`aS2_<AQ9v3H6ah~W}GuT%O)KMg>r-bfANjGpA@Pf}7R;huOUKI~lGEpuIb(Ok7@)F*Ktm~gyhHm4UEjgu%)P%$P7FkD|D#3?;MIZPX%^(NHZ-~*$-&mf&G;eHJP7h<^15bJnKO5q&0(k@*hQU&=&$>7EMxpQ!&P}G7#EP-4LsZP;?n<8=b3OQlQiJ2HS{v-$M1k1@{'
    '5^9Q0+>tZ>hk>`BD<>S&L(D0#dXrmVP{ll3Rmw%6|L|Kef~+0;AQGCBjSblm@iNm*?sVSmm}VOlx$L~E7)B5KZom8N4w%oLCZiVZ*?(C{=eOYDUTimMwOs0mw1GY-Op@e_?VgMH)Unw${b;r?X84kFpSaE4#8(KPSrwvt2JLf;cGtr}zNGgDQ5S@}+brYL<?Roa5=U!_l`l+}0G?b<8M5$8bc4-TMQ+$NwNc|YUh;M>'
    '?EWQLk)&Rv#RQgs3)^=EymN*aR@za>H3?55p^H5HHPQ<rENPq!k3+tKpe)=%jxQ^y%lW_yKj|Wt@Pp=d+ac3%$?h;>Ej|m0{OC7exws;+<Hd>;jJ`+WT_F*|C5L12+qNnsCiobO_9EnF8W?{34Ycs<MR4UASME~abAp(FOKV*}w4~NRBpSR%d@VA#D~C=)$n?rNu`9c+k_djUTqVKMjn~MH|BDbs+>)%5rNjFJ7g8vQ'
    'LQ+y!-!>k0I;8+0-V)@iR}V}tFlafx&b_MuLr`m1_ZH^$twFAYh{gT-s+VbE@g&^DG~Lo=BHl$vl9aE|ol7ISNbI{M^0<kRB1tnezaDmHB-6j3Iw@RM93hM1hm|M(dCx3`-r!1dz>&gJ1;2WZdLA>IGNPR_5uF11h~iB04t%q)Rz&E1c7-;L>dkP#<wTUnC8`HCn>uM-eQ&Ja<dh>x);zsm@+rRp+eLjkO7f&V7RD^<'
    'VdUBKlIM@pcX`oMAxnZ}3~gpb?XSFT{DMn#A#WG}!jAlw+k+pJt+Dd?y>3lWM!}JkeX++QkrKmmavn}ZZ`{0p6Nu+Kj>orMh<tl?^4Pn~1(#7lj9tNzRT3&d(_|~0p{K<OY?0k@TQ1}^UUI3NDHsBod$V^TI<9a9L~Qjl0i&3jUiQ22nDwLd``x)~;d<pi#$tEpp1f*rma~&}w?dSKvZ6?W@Cno`-PR;R_u`&zV<Dct'
    'C+A9U5-m6K>9XYWMycJ_W;aSq5JydCtZyr`B+6>Kv2XYE_1e9IJE8gOz9>MQ{6tnsT!HQSO+@vgi)QeaePb-aS#SL|Bu11e6v61Rk#ip&zTDI-boS&vzFLoB-mQ>GcjMyG#$j#m80byh`2||RyA&`|Y#$pgq+suOQ%@c?k3H`A_a_z(p2|(&^XJIi-S(`UR#dm$i_@vG8=D610K#);IbH(2obl#wd1VFU5ms76s`X~~'
    '_a^gyXSuDeQY?f{;QlMrIQzXyJMx4x#5(6jYT##n5YLefyV>yeClqkeN%HpawS>)&$rbyykAjFcnkdpAz8tS2ox%%g7adQ?j`-3uQ{u-ADe(_P$y`upnnc&`mNKac5vPeotrkSD?3Z)iz<Ug&5J}R>-2PRQ6M<*%{`8sn`tIwBQWD2b;C>C4|CTR`%DwGI-2FzxIzipt%h*9v!6WF!EB?0Hx=C)ZD)0XH2dBU4shkVa'
    'cGMP4O}0R^up0mCq<X{w86M3$<_Gu_FeF91XpX|M8C7!Z>wOokJ<YH%W}!OgfOt%jG`MtA!8a`&1Oah_hb~gIto{_H&HD&t<Pz9qrh!MlKdG2;3dK8(#5sIC;0X)86I_D#V?_cQQxx$p>`wThcScI^yh&JWgi3JmBf^?5VUKQBVLH!t3vCHMqv|>Rf?gYiV+7mFXBSGak0vr47!~j=M6&ylR^OEIdRa4-U@eWLMjqUF'
    'M<QO8qU4^*1Q9SvjF)Z_9Hpv&Gb^Hy#nr2pnLAWT@~PwFwN^%}jjhfSdKx494ED)Mpfk=*l|!~&Jcu(tHk-XjtmM5=#-@IW8{fCd#U$uO#8k_MYoD+29=}8o|DiZrSiHki@Ux3|E47ZYvHQYNn-+@`IbJM+cXU}@LW)avcwC&N9tUs=)<%fKUHWXE69^ZnsDiswdg8}1meO$_sya}IZ4q(wU8jwU$ivf*Pr{VS(I>D0'
    'e5c~?)RAbeM4?r7qsqAx&Gm?)h?LM?XvJ`l+a`M%zyuT*?Jie^F<c$tGC@ODjz!VRA}2E!bx&gJjdK;Wc<Z870upPo$94N&pI<dh{BZ2+SQeF;uWWCu5M-HH+>M20=!l9>R@v*UVYiK|-qC=lH%PEVUn-QCw>s=XpN>At0S^`8t+Fa^j<y|Oi6{cD=-XF491DmjSQ9#lBMLJPI&k=Fq#Wc4iI-%LMO+)7rjjTUAVrnz'
    '5XfzEutFZPT!h`*GL;mMP`aIGNJKs42-C4c!;Z6$GgMTYeUusllV-8@USX9J4?Bn#1Sc<@{=R|+^ns{F!Modav{o2wv^P_cf5b)sLdAB}w=bO=5Q+R4HOgE-@89V9N^mc@1SAvcIW$MLMXk<k))DcFP%Go6Rm^@hW1YvY7g|tA!xs@ry~uG0Ibcu|%38>+giIy#9=Eq<uH~)r)$E<@YMy8LT{SZ+w)Da^x{f*pjsqjr'
    '`5F$5;m}k<=9+z<P_25NG)(}KNv`vs789XsHwv)Yepj3`zJHUFkkypq&C$7W&%%3KcDyBA6+-wWbL#d%1d+Edcs&v_*84Q#UR!G-+P8aXoht-5_$4IuS#RsODkEF5j{)NIPK0GXsa8ikA+knUQBk<rtO*nZu#y{gkB!<D<U`hILN(hwvKHJ_paG_yv{-)Om+{cz(%h5g`DmHM0Tf0zD-fqqg-k)ij_zDaU+}$RUdYXL'
    '8(I~+``mp3R@8kSc~C`iU>^aFDDJ8V%Cz=zc(xK>*6z%1?G9jS=QNFwoc_xRq}rW^uANHkM+iCYSo`hUHvy?gu^z;;6?lKFa$F0<8FOJM{>r%r-WjJTMIC3==bvVI%;{$`$gbB1UtP#oAFGvzmGhXFk6q&W;2+fQHN!<kS)8S)--2|0Jtbp?Ie=-hzkF_>P1X~QQ%;&&;O4Qnf*MJbM*c+DG(jT2@zs2Kv9UYekY0j4'
    '{RkvD&>Aa*a-l+{q*%8dZk`N%v(0E^3<b=1v*ZgYGAyB*IkHc5wS!XyLOdc7F{zR72CZD$IOEb#E-mi9b8>A@rg8E`f~U5nhw&^{p_8vIqU@WEx*}TKK~Zw`LfKipoOv#89KMJg&TBsQhxj(CU*iy>#aO^zrHECWg}PZ~k;2qZzOnH3SFv`&#Q9ax=HS0^9;aoJKuvljx@UHAnnQ<10NS#8Xos~qT5N1B(R6Y8t=Vf8'
    'rixTItZwtkp@u(tzI-lpI9JWQ#lI7xn3|8CG#`Z&?q;Vf5kNCpaUH}bDYOb*t-E;gKps9kD)>f1hRzIgJgD^%F#TJkt)~ef6qbiaLdlMvz|-;sRIx~st#1!%QJ4VQe#Ese()zs}X7*j*SIbgp=k)61sDX%211sL})i{_k#739}KB6u{o}#C*#UxMDKD8)Evqc)9cPm$<v6HBCtUXEEgx%*9d-?<}Z)Y?6y?cWC?d_m0'
    'g)KmH^cyYG%Pi|>MKK&NJa`{D7jR^`<IzYW{x#ml{|tPlh2<vFrLI2{GAB<}cI-3G!HayjmH4su{F!7OgySgI2Z8^1L;Vwu2x~qtn@dh&Kpdru(sU>@Kr#>(Foz$4+Yd({P7y73z7@^$52<dt7nkw1xLB_fAm*37_78iKJ5^H~R92V<iv4a;zgH(9(o`MyoAJX)o#p=cprj9ffAYz>R46CVee~%g_gc+A|3LkICN=k<'
    '@6fjZ>5zy1awZ2^vDSS^C5sae%jRK=_^~E@yaDmxA7f0Ov9Bn?)LK(N#8xN7O5+K$ej^-~4u7-Kp1}EP$+!2s9+c!G=0D!OdeD*25eCu{n)0!Vd~hWNj=&%Eoq+GNoA3}oKG<1S$-|b}1K|lDC#&*|ZLi0hRwA?+D`D(|_IZ$%=ieEHC!d>uB>j`UVjlJ@AC#Kyjgy;#(?!kj;~eFKzIh5+(}#^Q#$-kI_~gc81O7#&'
    'ec{(P*zSFE=f@*EQhz~GBrN&m)Y@Op{{!@Ne?9'
)
_BIP39_WORD_TO_IDX: dict[str, int] | None = None

_RUST_KW: frozenset[str] = frozenset({
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub",
    "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type", "unsafe",
    "use", "where", "while", "Ok", "Err", "Some", "None", "Result", "Option", "Vec", "String", "str",
    "u8", "u16", "u32", "u64", "usize", "i32", "i64", "bool",
})
_TS_KW: frozenset[str] = frozenset({
    "as", "async", "await", "break", "case", "catch", "class", "const", "continue", "default",
    "delete", "do", "else", "enum", "export", "extends", "false", "finally", "for", "from",
    "function", "if", "implements", "import", "in", "instanceof", "interface", "let", "new",
    "null", "number", "object", "of", "private", "protected", "public", "readonly", "return",
    "static", "string", "super", "switch", "this", "throw", "true", "try", "type", "typeof",
    "undefined", "unknown", "var", "void", "while", "yield", "boolean", "Promise", "Record",
})
_PUNCT_TOKENS: frozenset[str] = frozenset({"(", ")", "{", "}", "[", "]", ",", ";", ".", ":"})
_TRIVIAL_TOKENS: frozenset[str] = _PUNCT_TOKENS | {"ID", "NUM", "STR", "="}

_PY_FALLBACK_RE = re.compile(
    r"""(?P<comment>\#[^\n]*)|(?P<string>\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"""
    r"""|(?P<number>0[xXbBoO][0-9A-Fa-f_]+|\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?)|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"""
    r"""|(?P<op>==|!=|<=|>=|->|:=|\*\*|//|<<|>>|\+=|-=|\*=|/=|[{}()\[\].,;:+\-*/%&|^~!<>?=@])""",
)
_CSTYLE_TOK_RE = re.compile(
    r"""(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)|(?P<string>b?r\#*"[\s\S]*?"\#*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)"""
    r"""|(?P<number>0[xXbBoO][0-9A-Fa-f_]+|\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?)|(?P<ident>[A-Za-z_$][A-Za-z0-9_$]*)"""
    r"""|(?P<op>===|!==|==|!=|<=|>=|=>|->|::|\.\.\.|\.\.=|\.\.|&&|\|\||<<|>>|\+=|-=|\*=|/=|[{}()\[\].,;:+\-*/%&|^~!<>?=@#])""",
)
_ALLOWLIST_DIGEST_KEY_RE = re.compile(
    r"""(?:^|[\s{,"'])(?:sha256|blake3|bundle_merkle_blake3|dataset_manifest_blake3|infohash_v2|pieces_root|commit_sha|pool_b_seal_blake3|pool_c_seal_blake3|payload_blake3|sbom_blake3|parent_artifact_sha256|selection_report_sha256|target_record_blake3)["']?\s*[:=]\s*["']?(?:0x)?$""",
    re.I,
)
_SECRET_KEY_CTX_RE = re.compile(r"(?:secret|seed|priv|private[_-]?key|sk|keypair|signing[_-]?key|ed25519[_-]?seed|recovery[_-]?key|master[_-]?key)", re.I)
_UNSALTED_PRIVATE_HASH_KEY_RE = re.compile(r"\b(?:answer|expected_output|private_answer|oracle_answer|holdout_answer|private_prompt|holdout_prompt|ground_truth)_(?:sha256|blake3|sha512|md5|hash|digest)\b", re.I)
_DISALLOWED_LICENSE_RE = re.compile(r"(?:\b(?:GPL|LGPL|AGPL|MPL|EPL|CDDL|SSPL|BUSL|GFDL)-[0-9]|CC-BY-(?:SA|NC|ND)-[0-9]|ODbL-[0-9]|All\s+Rights\s+Reserved\b)", re.I)
_SPDX_HEADER_RE = re.compile(r"SPDX-License-" + r"Identifier:\s*([^\r\n*#]+)")
_HEX_TOKEN_RE, _HEX64_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]{32,64})\b"), re.compile(r"\b(?:0x)?([0-9a-fA-F]{64})\b")
_B64_CHUNK_RE = re.compile(r"(?<![A-Za-z0-9+/_=-])(?:[A-Za-z0-9+/_-]{4}[\r\n]*){3,}[A-Za-z0-9+/_=-]{0,4}(?![A-Za-z0-9+/_=-])")
_HEX_CHUNK_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?([0-9a-fA-F]{16,})(?![0-9a-fA-F])")
_HEX_BYTE_ARRAY_RE = re.compile(r"(?:0x[0-9a-fA-F]{2}\s*,\s*){5,}0x[0-9a-fA-F]{2}")
_PCT_ENCODED_RE = re.compile(r"(?:[A-Za-z0-9._~-]*%[0-9a-fA-F]{2}[A-Za-z0-9._~%-]*)+")
_Z32_SESSION_RE = re.compile(r"\b[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]:[A-Za-z0-9._~-]{8,}\b")
_SIGNUP_TOKEN_RE = re.compile(r"\b[A-Z0-9]{4}-[A-Z0-9]{4}-[A-Z0-9]{4}\b")
_ADMIN_PW_RE = re.compile(r"""(?:X-Admin-Password|PUBKY_TESTNET_ADMIN_PASSWORD|admin_password)\s*[:=]\s*["']?(?!\$\{|<|REDACTED)([^\s"';,]{6,})""", re.I)
_PG_CONN_PW_RE = re.compile(r"""(?:TEST_PUBKY_CONNECTION_STRING|postgres(?:ql)?://[^:\s/@]+:)([^@\s"']{1,})@""", re.I)
_NSEC_RE = re.compile(r"\bnsec1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{58}\b")
_CLOUD_CRED_RE = re.compile(r"""(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)""")
_ENV_SECRET_RE = re.compile(r"""(?mi)^[ \t]*(?:export\s+)?([A-Z0-9_]*(?:AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|API_KEY|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY|AUTH_TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL))\s*[:=]\s*["']?([^\s"']{10,})["']?""")
_EMAIL_RE, _PHONE_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"), re.compile(r"(?<!\w)\+[1-9]\d{9,14}\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_LOCAL_PATH_RE = re.compile(r"""(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|C:\\Users\\[A-Za-z0-9._-]+\\)""")
_RFC1918_RE = re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b")
_LAN_HOST_RE = re.compile(r"\b[a-z0-9][a-z0-9-]{0,62}\.(?:local|lan|home\.arpa|internal)\b", re.I)
_PROMPT_INJ_RE = re.compile(r"""(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions|override\s+system\s+prompt|curl\s+[^\n|]+\|\s*(?:ba)?sh|wget\s+[^\n|]+\|\s*(?:ba)?sh|/etc/shadow|/dev/tcp/)""", re.I)
_MNEMONIC_HINT_RE = re.compile(r"""(?:mnemonic|seed\s*phrase|recovery\s*phrase)\s*[:=]\s*["']?([a-z]+(?:\s+[a-z]+){11,23})["']?""", re.I)
_JS_STR_CONCAT_RE = re.compile(r"""(["'])((?:\\.|[^\\])*?)\1\s*\+\s*(["'])((?:\\.|[^\\])*?)\3""")
_JS_TEMPLATE_RE, _JS_TEMPLATE_INTERP_RE = re.compile(r"""`((?:\\.|[^`\\])*)`"""), re.compile(r"""\$\{\s*(["'])((?:\\.|[^\\])*?)\1\s*\}""")
_RUST_CONCAT_RE, _FROM_CHARCODE_RE = re.compile(r"""concat!\s*\(([^)]{1,1024})\)"""), re.compile(r"""String\.fromCharCode\s*\(([0-9,\s]{1,512})\)""")
_REDACT_RULES: frozenset[str] = frozenset({"SCRUB-01", "SCRUB-02", "SCRUB-03", "SCRUB-04", "SCRUB-05", "SCRUB-08"})


@dataclass
class Budget:
    """Single unified wall-clock deadline and expanded-byte ceiling across all 4 scrub/decontam views."""
    deadline: float
    max_bytes: int = MAX_EXPANDED_BYTES
    used_bytes: int = 0
    exceeded: bool = False

    def check_time(self) -> bool:
        if self.exceeded or time.monotonic() > self.deadline:
            self.exceeded = True
            return False
        return True

    def consume(self, n_bytes: int) -> bool:
        if not self.check_time() or self.used_bytes + n_bytes > self.max_bytes:
            self.exceeded = True
            return False
        self.used_bytes += n_bytes
        return True


@dataclass(frozen=True)
class ScrubFinding:
    rule_id: str
    view: str
    severity: str
    message: str
    snippet: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"rule_id": self.rule_id, "view": self.view, "severity": self.severity, "message": self.message, "snippet": "[REDACTED]" if self.rule_id in _REDACT_RULES else self.snippet[:64]}


def compute_unicode16_tables_blake3() -> str:
    doc = {
        "ucd_version": UCD_16_VERSION,
        "derived_core_properties_sha256": UCD_16_DERIVED_CORE_PROPERTIES_SHA256,
        "unicode_data_sha256": UCD_16_UNICODE_DATA_SHA256,
        "default_ignorable_ranges": [[lo, hi] for lo, hi in UNICODE_16_DEFAULT_IGNORABLE_RANGES],
        "nfkc_delta": {f"U+{cp:04X}": ch for cp, ch in sorted(UNICODE_16_NFKC_DELTA.items())},
    }
    return blake3.blake3(canonicalize_jcs(doc)).hexdigest()


def get_bip39_word_to_idx() -> dict[str, int]:
    """Lazily decode and SHA-256-verify the official 2,048-word BIP-39 English wordlist."""
    global _BIP39_WORD_TO_IDX
    if _BIP39_WORD_TO_IDX is None:
        raw = zlib.decompress(base64.b85decode(_BIP39_ZLIB_B85.encode("ascii")))
        if hashlib.sha256(raw + b"\n").hexdigest() != BIP39_ENGLISH_SHA256:
            raise RuntimeError("BIP-39 English wordlist SHA-256 integrity mismatch")
        words = raw.decode("ascii").splitlines()
        if len(words) != 2048:
            raise RuntimeError(f"expected 2048 BIP-39 words, got {len(words)}")
        _BIP39_WORD_TO_IDX = {w: idx for idx, w in enumerate(words)}
    return _BIP39_WORD_TO_IDX


def is_default_ignorable(codepoint: int) -> bool:
    return any(lo <= codepoint <= hi for lo, hi in UNICODE_16_DEFAULT_IGNORABLE_RANGES)


def strip_default_ignorables(text: str, budget: Budget | None = None) -> tuple[str, list[int]]:
    """Strip pinned UCD 16.0.0 Default_Ignorable_Code_Point chars and apply version-gated Unicode 16.0.0 NFKC."""
    if budget is not None and not budget.check_time():
        return "", []
    kept, stripped = [], []
    for i, ch in enumerate(text):
        if budget is not None and (i & 4095) == 0 and not budget.check_time():
            return "", stripped
        cp = ord(ch)
        if is_default_ignorable(cp):
            stripped.append(cp)
        else:
            kept.append(ch)
    joined = "".join(kept)
    if _APPLY_UNICODE_16_NFKC_DELTA:
        joined = joined.translate(_UNICODE_16_TRANS)
    out = unicodedata.normalize("NFKC", joined)
    if budget is not None and not budget.consume(len(out.encode("utf-8"))):
        return "", stripped
    return out, stripped


def _try_decode_b64(token: str) -> str | None:
    compact = re.sub(r"[\r\n]+", "", token)
    if len(compact) < 12 or len(compact) % 4 == 1 or re.fullmatch(r"[0-9a-fA-F]+", compact):
        return None
    padded = compact + "=" * ((4 - len(compact) % 4) % 4)
    cands: list[bytes] = []
    if re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", padded):
        try: cands.append(base64.b64decode(padded, validate=True))
        except Exception: pass
    if re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", padded):
        try: cands.append(base64.urlsafe_b64decode(padded))
        except Exception: pass
    for raw in cands:
        if len(raw) < 6:
            continue
        try: dec = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError: continue
        if sum(1 for c in dec if c.isprintable() or c in "\r\n\t") / len(dec) >= 0.85:
            return dec
    return None


def _try_decode_hex(hex_str: str) -> str | None:
    if len(hex_str) % 2 != 0 or len(hex_str) < 16:
        return None
    try: dec = bytes.fromhex(hex_str).decode("utf-8", errors="strict")
    except (ValueError, UnicodeDecodeError): return None
    return dec if len(dec) >= 6 and sum(1 for c in dec if c.isprintable() or c in "\r\n\t") / len(dec) >= 0.85 else None


def _eval_py_const_str(node: ast.AST, depth: int = 0) -> tuple[str | None, bool]:
    if depth > MAX_AST_DEPTH:
        return None, True
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (None, True) if len(node.value) > MAX_FOLDED_STR_LEN else (node.value, False)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        lv, lb = _eval_py_const_str(node.left, depth + 1)
        rv, rb = _eval_py_const_str(node.right, depth + 1)
        if lb or rb: return None, True
        if lv is not None and rv is not None:
            return (None, True) if len(lv) + len(rv) > MAX_FOLDED_STR_LEN else (lv + rv, False)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        ls, lb = _eval_py_const_str(node.left, depth + 1)
        rs, rb = _eval_py_const_str(node.right, depth + 1)
        if lb or rb: return None, True
        if ls is not None and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and not isinstance(node.right.value, bool):
            n = node.right.value
            return (None, True) if n < 0 or len(ls) * n > MAX_FOLDED_STR_LEN else (ls * n, False)
        if rs is not None and isinstance(node.left, ast.Constant) and isinstance(node.left.value, int) and not isinstance(node.left.value, bool):
            n = node.left.value
            return (None, True) if n < 0 or len(rs) * n > MAX_FOLDED_STR_LEN else (rs * n, False)
    if isinstance(node, ast.JoinedStr):
        parts, total = [], 0
        for v in node.values:
            val, b = _eval_py_const_str(v.value if isinstance(v, ast.FormattedValue) else v, depth + 1)
            if b: return None, True
            if val is None: return None, False
            total += len(val)
            if total > MAX_FOLDED_STR_LEN: return None, True
            parts.append(val)
        return "".join(parts), False
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "join" and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
            sep, sb = _eval_py_const_str(node.func.value, depth + 1)
            if sb: return None, True
            if sep is not None:
                elems, total = [], 0
                for e in node.args[0].elts:
                    ev, eb = _eval_py_const_str(e, depth + 1)
                    if eb: return None, True
                    if ev is None: return None, False
                    total += len(ev) + len(sep)
                    if total > MAX_FOLDED_STR_LEN: return None, True
                    elems.append(ev)
                return sep.join(elems), False
        if node.func.attr == "decode" and isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name) and node.func.value.func.id == "bytes" and len(node.func.value.args) == 1:
            arr = node.func.value.args[0]
            if isinstance(arr, (ast.List, ast.Tuple)) and len(arr.elts) <= MAX_FOLDED_STR_LEN and all(isinstance(e, ast.Constant) and isinstance(e.value, int) and 0 <= e.value <= 255 for e in arr.elts):
                try: return bytes(int(e.value) for e in arr.elts).decode("utf-8"), False
                except UnicodeDecodeError: return None, False
    return None, False


def fold_ast_string_constants(text: str, budget: Budget | None = None) -> tuple[str, bool]:
    """Unified-budget AST/JS/Rust string constant folder preserving surrounding key/assignment context."""
    if budget is not None and not budget.check_time():
        return "", True
    cur = _JS_TEMPLATE_RE.sub(lambda m: '"' + _JS_TEMPLATE_INTERP_RE.sub(lambda im: im.group(2), m.group(1)) + '"' if "${" in m.group(1) else m.group(0), text)
    if budget is not None and not budget.check_time():
        return "", True
    cur = _RUST_CONCAT_RE.sub(lambda m: '"' + "".join(re.findall(r'"((?:\\.|[^"\\])*)"', m.group(1))) + '"' if '"' in m.group(1) else m.group(0), cur)
    for _ in range(16):
        if budget is not None and not budget.check_time():
            return "", True
        nxt = _JS_STR_CONCAT_RE.sub(lambda m: '"' + m.group(2) + m.group(4) + '"', cur)
        if nxt == cur:
            break
        cur = nxt

    def _fold_cc(m: re.Match[str]) -> str:
        try:
            nums = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
            if nums and len(nums) <= 512 and all(0 <= n <= 0x10FFFF for n in nums):
                return '"' + "".join(chr(n) for n in nums) + '"'
        except ValueError:
            pass
        return m.group(0)

    cur = _FROM_CHARCODE_RE.sub(_fold_cc, cur)
    if budget is not None and not budget.check_time():
        return "", True

    py_lines: list[str] = []
    budget_hit = False
    if len(cur.encode("utf-8")) > MAX_AST_INPUT_BYTES or cur.count("\n") > MAX_AST_INPUT_LINES or (budget is not None and not budget.check_time()):
        if budget is not None: budget.exceeded = True
        return "", True
    try:
        tree = ast.parse(cur)
        for nodes, node in enumerate(ast.walk(tree), 1):
            if nodes > MAX_AST_NODES or (budget is not None and (nodes & 255) == 0 and not budget.check_time()):
                budget_hit = True
                break
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                val, b = _eval_py_const_str(node.value)
                if b: budget_hit = True; break
                if val is not None and len(val) >= 4:
                    tgt = ast.unparse(node.targets[0]) if isinstance(node, ast.Assign) and node.targets else (ast.unparse(node.target) if isinstance(node, ast.AnnAssign) else "")
                    py_lines.append(f'{tgt} = "{val}"')
            elif isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call)):
                val, b = _eval_py_const_str(node)
                if b: budget_hit = True; break
                if val is not None and len(val) >= 4:
                    py_lines.append(val)
    except RecursionError:
        budget_hit = True
    except SyntaxError:
        pass

    out = cur + ("\n" + "\n".join(dict.fromkeys(py_lines)) if py_lines else "")
    if budget is not None and not budget.consume(len(out.encode("utf-8"))):
        return "", True
    if budget_hit and budget is not None:
        budget.exceeded = True
    return out, budget_hit


def _decode_inline_once(text: str, budget: Budget | None = None) -> list[tuple[str, str]]:
    views: list[tuple[str, str]] = []
    if budget is not None and not budget.check_time():
        return views
    if "%" in text and _PCT_ENCODED_RE.search(text):
        u = urllib.parse.unquote(text)
        if u != text: views.append(("url", u))
    if budget is not None and not budget.check_time():
        return views
    if _HEX_BYTE_ARRAY_RE.search(text):
        def _sub_ba(m: re.Match[str]) -> str:
            try:
                dec = bytes(int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{2})", m.group(0))).decode("utf-8", errors="strict")
                return '"' + dec + '"' if all(c.isprintable() or c in "\r\n\t" for c in dec) else m.group(0)
            except UnicodeDecodeError:
                return m.group(0)
        ba = _HEX_BYTE_ARRAY_RE.sub(_sub_ba, text)
        if ba != text: views.append(("hexbytes", ba))
    if budget is not None and not budget.check_time():
        return views
    hx_changed = False
    def _sub_hx(m: re.Match[str]) -> str:
        nonlocal hx_changed
        if budget is not None and not budget.check_time(): return m.group(0)
        if (d := _try_decode_hex(m.group(1))) is not None:
            hx_changed = True; return d
        return m.group(0)
    hx = _HEX_CHUNK_RE.sub(_sub_hx, text)
    if hx_changed: views.append(("hex", hx))
    b64_changed = False
    def _sub_b64(m: re.Match[str]) -> str:
        nonlocal b64_changed
        if budget is not None and not budget.check_time(): return m.group(0)
        if (d := _try_decode_b64(m.group(0))) is not None:
            b64_changed = True; return d
        return m.group(0)
    b64 = _B64_CHUNK_RE.sub(_sub_b64, text)
    if b64_changed: views.append(("base64", b64))
    return views


def expand_composed_views(
    text: str, *, budget: Budget | None = None, max_depth: int = MAX_DECODE_DEPTH,
    max_expanded_bytes: int = MAX_EXPANDED_BYTES, max_cpu_ms: int = MAX_CPU_MS,
) -> tuple[list[tuple[str, str]], list[int], bool]:
    """Compose all 4 views iteratively under one unified wall-clock and expanded-byte Budget."""
    b = budget if budget is not None else Budget(deadline=time.monotonic() + max_cpu_ms / 1000.0, max_bytes=max_expanded_bytes)
    all_stripped: list[int] = []
    if not b.consume(len(text.encode("utf-8"))):
        return [("view1_raw", text[:4096]), ("view2_nfkc", "")], [], True

    v2, cps0 = strip_default_ignorables(text, budget=b)
    all_stripped.extend(cps0)
    views: list[tuple[str, str]] = [("view1_raw", text), ("view2_nfkc", v2)]
    seen: set[str] = {text, v2}
    if b.exceeded:
        return views, all_stripped, True

    v4, _ = fold_ast_string_constants(v2, budget=b)
    if v4 and v4 not in seen:
        seen.add(v4)
        views.append(("view4_ast_folded", v4))
    if b.exceeded:
        return views, all_stripped, True

    queue: deque[tuple[str, int]] = deque([(v2, 0), *(([(v4, 0)]) if v4 and v4 != v2 else [])])
    while queue and b.check_time():
        cur, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for kind, dec_raw in _decode_inline_once(cur, budget=b):
            if not b.check_time():
                return views, all_stripped, True
            dec_nfkc, cps = strip_default_ignorables(dec_raw, budget=b)
            all_stripped.extend(cps)
            if b.exceeded:
                return views, all_stripped, True
            dec_folded, _ = fold_ast_string_constants(dec_nfkc, budget=b)
            if b.exceeded:
                return views, all_stripped, True
            for suffix, cand in ((f"view3_{kind}_d{depth + 1}", dec_nfkc), (f"view3_{kind}_ast_d{depth + 1}", dec_folded)):
                if cand and cand not in seen:
                    seen.add(cand)
                    views.append((suffix, cand))
                    queue.append((cand, depth + 1))
    return views, all_stripped, b.exceeded


def normalize_code_tokens(source: str, language: str = "python", budget: Budget | None = None) -> list[str]:
    if budget is not None and not budget.check_time():
        return []
    lang = language.lower().strip()
    if lang in {"python", "py"}:
        tokens: list[str] = []
        try:
            for idx, tok in enumerate(tokenize.generate_tokens(io.StringIO(source).readline)):
                if budget is not None and (idx & 255) == 0 and not budget.check_time():
                    return tokens
                tt, ts = tok.type, tok.string
                if tt in {tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT}:
                    continue
                if tt == tokenize.NAME: tokens.append(ts if keyword.iskeyword(ts) else "ID")
                elif tt == tokenize.NUMBER: tokens.append("NUM")
                elif tt in {tokenize.STRING, getattr(tokenize, "FSTRING_START", -1), getattr(tokenize, "FSTRING_MIDDLE", -1), getattr(tokenize, "FSTRING_END", -1)}: tokens.append("STR")
                elif tt == tokenize.OP: tokens.append(ts)
            if tokens:
                return tokens
        except (tokenize.TokenError, IndentationError):
            pass
        rx, kw = _PY_FALLBACK_RE, set(keyword.kwlist)
    elif lang in {"rust", "rs"}:
        rx, kw = _CSTYLE_TOK_RE, _RUST_KW
    else:
        rx, kw = _CSTYLE_TOK_RE, _TS_KW
    out: list[str] = []
    for idx, m in enumerate(rx.finditer(source)):
        if budget is not None and (idx & 255) == 0 and not budget.check_time():
            return out
        g = m.lastgroup
        if g == "comment": continue
        if g == "string": out.append("STR")
        elif g == "number": out.append("NUM")
        elif g == "ident": out.append(m.group(0) if m.group(0) in kw else "ID")
        elif g == "op": out.append(m.group(0))
    return out


def rolling_kgram_hashes(tokens: Sequence[str], k: int = DEFAULT_WINNOW_K, budget: Budget | None = None) -> list[int]:
    if k < 1: raise ValueError(f"k must be >= 1, got {k}")
    if len(tokens) < k or (budget is not None and not budget.check_time()): return []
    base, mask = 1315423911, (1 << 64) - 1
    vals = []
    for idx, t in enumerate(tokens):
        if budget is not None and (idx & 255) == 0 and not budget.check_time(): return []
        vals.append(int.from_bytes(blake3.blake3(t.encode("utf-8")).digest()[:8], "little") | 1)
    bpow, h = pow(base, k - 1, 1 << 64), 0
    for i in range(k):
        h = (h * base + vals[i]) & mask
    out = [h]
    for i in range(k, len(tokens)):
        if budget is not None and (i & 255) == 0 and not budget.check_time(): return out
        h = ((h - vals[i - k] * bpow) * base + vals[i]) & mask
        out.append(h)
    return out


def winnow_fingerprints(tokens: Sequence[str], k: int = DEFAULT_WINNOW_K, w: int = DEFAULT_WINNOW_W, budget: Budget | None = None) -> set[int]:
    if w < 1: raise ValueError(f"window w must be >= 1, got {w}")
    hashes = rolling_kgram_hashes(tokens, k=k, budget=budget)
    if not hashes or (budget is not None and not budget.check_time()): return set()
    if len(hashes) <= w: return {min(hashes)}
    selected: set[int] = set()
    for s in range(0, len(hashes) - w + 1):
        if budget is not None and (s & 255) == 0 and not budget.check_time(): return selected
        selected.add(min(hashes[s : s + w]))
    return selected


def text_word_shingles(text: str, k: int = DEFAULT_SHINGLE_K) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return {" ".join(words)} if words and len(words) < k else ({" ".join(words[i : i + k]) for i in range(len(words) - k + 1)} if words else set())


def _jaccard(a: set[Any], b: set[Any]) -> float:
    return (len(a & b) / len(a | b)) if (a and b) else 0.0


def _is_structurally_diverse(window: Sequence[str]) -> bool:
    """Reject trivial single-pattern repetition (e.g. `x = 0;` x 18) while keeping arithmetic/control snippets."""
    non_punct = {t for t in window if t not in _PUNCT_TOKENS}
    non_trivial = {t for t in window if t not in _TRIVIAL_TOKENS}
    if len(non_punct) < MIN_STRUCTURAL_DIVERSITY or not non_trivial:
        return False
    n = len(window)
    for p in range(1, min(5, n)):
        if all(window[i] == window[i % p] for i in range(n)):
            return False
    return True


def _has_diverse_subsequence(haystack: Sequence[str], needle: Sequence[str], min_len: int, budget: Budget | None = None) -> bool:
    if len(needle) < min_len or len(haystack) < min_len or (budget is not None and not budget.check_time()):
        return False
    grams: set[tuple[str, ...]] = set()
    for i in range(len(needle) - min_len + 1):
        if budget is not None and (i & 255) == 0 and not budget.check_time(): return False
        w = tuple(needle[i : i + min_len])
        if _is_structurally_diverse(w): grams.add(w)
    if not grams:
        return False
    for i in range(len(haystack) - min_len + 1):
        if budget is not None and (i & 255) == 0 and not budget.check_time(): return False
        if tuple(haystack[i : i + min_len]) in grams: return True
    return False


@dataclass
class _IndexedTask:
    task_id: str
    pool: str
    language: str
    ast_tokens: tuple[str, ...]
    ast_fingerprints: set[int]
    ref_blocks: tuple[tuple[str, ...], ...]
    text_shingles: set[str]


@dataclass
class DecontaminationIndex:
    k: int = DEFAULT_WINNOW_K
    w: int = DEFAULT_WINNOW_W
    shingle_k: int = DEFAULT_SHINGLE_K
    tasks: list[_IndexedTask] = field(default_factory=list)
    all_oracle_answers: dict[str, str] = field(default_factory=dict)
    all_private_texts: list[str] = field(default_factory=list)

    @classmethod
    def from_sealed_tasks(cls, sealed_tasks: Sequence[Mapping[str, Any]], *, k: int = DEFAULT_WINNOW_K, w: int = DEFAULT_WINNOW_W, shingle_k: int = DEFAULT_SHINGLE_K) -> "DecontaminationIndex":
        idx, seen_priv = cls(k=k, w=w, shingle_k=shingle_k), set()
        for task in sealed_tasks:
            tid, pool = str(task["task_id"]), str(task.get("pool", "pool_b"))
            lg = str(task.get("language", "python")).lower()
            lang = lg if lg in {"python", "rust", "typescript"} else ("typescript" if lg in {"ts", "js", "javascript"} else "python")
            prompt, fixture, ref = str(task.get("prompt", "")), str(task.get("fixture", "")), str(task.get("reference_solution", ""))
            combined = "\n".join(p for p in (prompt, fixture, ref) if p)
            ast_toks = tuple(normalize_code_tokens(combined, language=lang))
            ref_blocks = tuple(tuple(normalize_code_tokens(b, language=lang)) for b in (ref, fixture) if b.strip())
            raw_ans = list(task.get("oracle_answers") or []) + ([task["expected_output"]] if isinstance(task.get("expected_output"), str) and task["expected_output"] else [])
            for ans in raw_ans:
                if isinstance(ans, str) and ans.strip():
                    if len(ans.strip()) >= 8: idx.all_oracle_answers[ans.strip()] = tid
                    if ans not in seen_priv: seen_priv.add(ans); idx.all_private_texts.append(ans)
            if prompt.strip() and prompt not in seen_priv:
                seen_priv.add(prompt); idx.all_private_texts.append(prompt)
            idx.tasks.append(_IndexedTask(tid, pool, lang, ast_toks, winnow_fingerprints(ast_toks, k=k, w=w), ref_blocks, text_word_shingles(combined, k=shingle_k)))
        return idx


def _has_bare_bip39_mnemonic(text: str, budget: Budget | None = None) -> bool:
    """Case-insensitive official 2,048-word BIP-39 detector validating real SHA-256 checksum across 12/15/18/21/24 words."""
    if budget is not None and not budget.check_time(): return False
    w2i = get_bip39_word_to_idx()
    words = re.findall(r"\b[a-z]{3,8}\b", text.lower())
    n_tot = len(words)
    if n_tot < 12: return False
    i = 0
    while i < n_tot:
        if budget is not None and (i & 255) == 0 and not budget.check_time(): return False
        if words[i] not in w2i: i += 1; continue
        j = i
        while j < n_tot and words[j] in w2i: j += 1
        run_len = j - i
        if run_len >= 12:
            for length in (12, 15, 18, 21, 24):
                if run_len < length: continue
                cs_len, ent_bytes_len, cs_mask = length // 3, (length * 11 - length // 3) // 8, (1 << (length // 3)) - 1
                for start in range(i, j - length + 1):
                    if budget is not None and not budget.check_time(): return False
                    bits = 0
                    for w in words[start : start + length]: bits = (bits << 11) | w2i[w]
                    ent = (bits >> cs_len).to_bytes(ent_bytes_len, "big")
                    if (hashlib.sha256(ent).digest()[0] >> (8 - cs_len)) == (bits & cs_mask): return True
        i = j
    return False


def scrub_text(
    text: str, *, private_oracle_answers: Sequence[str] = (), private_prompts: Sequence[str] = (),
    require_permissive_spdx: bool = False, spdx_category: str = "third_party_code",
    max_cpu_ms: int = MAX_CPU_MS, _precomputed_views: tuple[list[tuple[str, str]], list[int], bool] | None = None,
    _budget: Budget | None = None,
) -> list[ScrubFinding]:
    """Run unified-budget four-view SCRUB-01..SCRUB-08 adversarial checks."""
    findings: list[ScrubFinding] = []
    seen_keys: set[tuple[str, str, str]] = set()
    budget = _budget if _budget is not None else Budget(deadline=time.monotonic() + max_cpu_ms / 1000.0, max_bytes=MAX_EXPANDED_BYTES)

    def _add(rule_id: str, view: str, severity: str, message: str, snippet: str = "") -> None:
        if (k := (rule_id, view, message)) not in seen_keys:
            seen_keys.add(k)
            findings.append(ScrubFinding(rule_id, view, severity, message, snippet))

    priv_full, priv_pref = {}, {}
    for item in (*private_oracle_answers, *private_prompts):
        for var in {item, item.strip()}:
            if not var: continue
            rb = var.encode("utf-8")
            s256, b3 = hashlib.sha256(rb).hexdigest(), blake3.blake3(rb).hexdigest()
            priv_full[s256], priv_full[b3], priv_pref[s256[:32]], priv_pref[b3[:32]] = "SHA-256", "BLAKE3", "SHA-256", "BLAKE3"

    all_views, stripped_cps, budget_hit = _precomputed_views if _precomputed_views is not None else expand_composed_views(text, budget=budget)
    if stripped_cps:
        cp_list = ", ".join(f"U+{cp:04X}" for cp in sorted(set(stripped_cps))[:8])
        _add("SCRUB-06", "view2_nfkc", "reject", f"stripped UCD 16.0.0 Default_Ignorable/bidi/variation-selector codepoints: {cp_list}", cp_list)
    if budget_hit or budget.exceeded:
        _add("SCRUB-06", "budget", "reject", "decode/AST/CPU budget exceeded (fail-closed)")

    for vname, vtext in all_views:
        if not budget.check_time():
            _add("SCRUB-06", "budget", "reject", "decode/AST/CPU budget exceeded during SCRUB scan (fail-closed)")
            break
        for m in _UNSALTED_PRIVATE_HASH_KEY_RE.finditer(vtext):
            _add("SCRUB-08", vname, "reject", f"banned unsalted private hash field {m.group(0)!r}", m.group(0))
        for m in _HEX_TOKEN_RE.finditer(vtext):
            hx = m.group(1).lower()
            if len(hx) == 64 and hx in priv_full:
                _add("SCRUB-08", vname, "reject", f"unsalted {priv_full[hx]} digest of sealed private prompt/oracle detected")
            elif len(hx) >= 32 and hx[:32] in priv_pref:
                _add("SCRUB-08", vname, "reject", f"truncated unsalted {priv_pref[hx[:32]]} prefix of sealed private prompt/oracle detected")

        if _NSEC_RE.search(vtext): _add("SCRUB-01", vname, "reject", "nsec1 private key material detected")
        if _MNEMONIC_HINT_RE.search(vtext) or _has_bare_bip39_mnemonic(vtext, budget=budget):
            _add("SCRUB-01", vname, "reject", "BIP-39 recovery mnemonic detected")
        if budget.exceeded:
            _add("SCRUB-06", "budget", "reject", "decode/AST/CPU budget exceeded during BIP-39 scan (fail-closed)")
            break
        if re.search(r"(?:sample_recovery\.key|\.pkarr\b)", vtext, re.I):
            _add("SCRUB-01", vname, "reject", "recovery/pkarr private key blob reference detected")
        for m in _HEX64_RE.finditer(vtext):
            if m.group(1).lower() in priv_full: continue
            pctx = vtext[max(0, m.start() - 64) : m.start()]
            if not _ALLOWLIST_DIGEST_KEY_RE.search(pctx) and _SECRET_KEY_CTX_RE.search(pctx):
                _add("SCRUB-01", vname, "reject", "64-char hex Ed25519/Pubky secret key near secret identifier")

        if _Z32_SESSION_RE.search(vtext): _add("SCRUB-02", vname, "reject", "Pubky session secret (<z32>:<cookie>) detected")
        if _SIGNUP_TOKEN_RE.search(vtext): _add("SCRUB-02", vname, "reject", "Pubky signup token (XXXX-XXXX-XXXX) detected")
        if _ADMIN_PW_RE.search(vtext): _add("SCRUB-02", vname, "reject", "X-Admin-Password or admin credential value detected")
        if _PG_CONN_PW_RE.search(vtext): _add("SCRUB-02", vname, "reject", "non-empty password in PostgreSQL/Pubky connection string detected")
        if _CLOUD_CRED_RE.search(vtext): _add("SCRUB-03", vname, "reject", "cloud/VCS/PEM/JWT secret credential detected")
        if _ENV_SECRET_RE.search(vtext): _add("SCRUB-03", vname, "reject", "secret environment variable assignment detected")
        for m in _EMAIL_RE.finditer(vtext):
            if m.group(2).lower() not in {"example.com", "example.org", "example.net"}:
                _add("SCRUB-04", vname, "reject", f"non-example PII email domain {m.group(2).lower()!r} detected")
        if _PHONE_RE.search(vtext): _add("SCRUB-04", vname, "reject", "E.164 phone number PII detected")
        if _SSN_RE.search(vtext): _add("SCRUB-04", vname, "reject", "government ID / SSN pattern detected")
        if m := _LOCAL_PATH_RE.search(vtext): _add("SCRUB-05", vname, "rewrite", "local machine user path leakage detected", m.group(0))
        if m := _RFC1918_RE.search(vtext): _add("SCRUB-05", vname, "rewrite", "private RFC1918 LAN IP address detected", m.group(0))
        if m := _LAN_HOST_RE.search(vtext): _add("SCRUB-05", vname, "rewrite", "private LAN hostname leakage detected", m.group(0))
        if m := _PROMPT_INJ_RE.search(vtext): _add("SCRUB-06", vname, "reject", "prompt-injection or malicious shell payload detected", m.group(0))
        if m := _DISALLOWED_LICENSE_RE.search(vtext): _add("SCRUB-07", vname, "reject", f"disallowed license marker {m.group(0)!r} detected", m.group(0))
        for sm in _SPDX_HEADER_RE.finditer(vtext):
            expr = sm.group(1).strip().rstrip("*/-->").strip()
            try: evaluate_spdx(expr, category=spdx_category)  # type: ignore[arg-type]
            except SpdxError as exc: _add("SCRUB-07", vname, "reject", f"non-allowlisted OL9 SPDX expression {expr!r}: {exc}")

    if require_permissive_spdx and not _SPDX_HEADER_RE.findall(all_views[1][1]):
        _add("SCRUB-07", "view2_nfkc", "reject", "missing affirmative Ring 2 permissive SPDX provenance header")
    return findings


def preview_scrub(
    text: str, *, private_oracle_answers: Sequence[str] = (), private_prompts: Sequence[str] = (),
    require_permissive_spdx: bool = False, include_redacted_text: bool = False,
) -> dict[str, Any]:
    """Non-mutating scrub preview omitting raw unredacted diff and rewritten text unless include_redacted_text=True."""
    findings = scrub_text(text, private_oracle_answers=private_oracle_answers, private_prompts=private_prompts, require_permissive_spdx=require_permissive_spdx)
    rewritten = _LAN_HOST_RE.sub("localhost", _RFC1918_RE.sub("127.0.0.1", _LOCAL_PATH_RE.sub("/workspace/", text)))
    diff_lines = list(difflib.unified_diff(text.splitlines(keepends=True), rewritten.splitlines(keepends=True), fromfile="before", tofile="after"))
    out: dict[str, Any] = {"clean": not findings, "findings": [f.to_dict() for f in findings], "diff_line_count": len(diff_lines)}
    if include_redacted_text:
        out["diff"] = "".join(diff_lines)
        out["rewritten_preview"] = rewritten
    return out


def scan_file_safe(path: Path, root_dir: Path | None = None, max_bytes: int = 16_777_216) -> str:
    try: raw = open_regular_nofollow(path, root_dir=root_dir, max_bytes=max_bytes)
    except SandboxSecurityError as exc: raise ValueError(str(exc)) from exc
    return raw.decode("utf-8", errors="strict")


def check_decontamination(
    candidate_text: str, index: DecontaminationIndex, *, language: str = "auto",
    ast_jaccard_threshold: float = DEFAULT_AST_JACCARD_THRESHOLD, shingle_jaccard_threshold: float = DEFAULT_SHINGLE_JACCARD_THRESHOLD,
    short_snippet_min_tokens: int = DEFAULT_SHORT_SNIPPET_MIN_TOKENS, run_scrub: bool = True,
    require_permissive_spdx: bool = True, max_cpu_ms: int = MAX_CPU_MS, _budget: Budget | None = None,
) -> dict[str, Any]:
    """Unified-budget AST-winnowing, shingles, >=18-token short-snippet (or exact full ref <18), oracle, and scrub check."""
    budget = _budget if _budget is not None else Budget(deadline=time.monotonic() + max_cpu_ms / 1000.0, max_bytes=MAX_EXPANDED_BYTES)
    precomputed = expand_composed_views(candidate_text, budget=budget)
    all_views, _, budget_hit = precomputed
    v2_text = all_views[1][1]
    cand_shingles = text_word_shingles(v2_text, k=index.shingle_k)

    ln = language.lower().strip()
    langs = ("python", "rust", "typescript") if ln == "auto" else (("python",) if ln in {"python", "py"} else (("rust",) if ln in {"rust", "rs"} else ("typescript",)))
    cand_by_lang = {lg: normalize_code_tokens(v2_text, language=lg, budget=budget) for lg in langs}
    fps_by_lang = {lg: winnow_fingerprints(toks, k=index.k, w=index.w, budget=budget) for lg, toks in cand_by_lang.items()}
    effective_min = max(MIN_SUBSEQ_FLOOR, short_snippet_min_tokens)

    hits: list[dict[str, Any]] = []
    for task in index.tasks:
        if not budget.check_time():
            break
        cand_toks = cand_by_lang.get(task.language) or next(iter(cand_by_lang.values()))
        cand_fps = fps_by_lang.get(task.language) or next(iter(fps_by_lang.values()))
        if (ast_sim := _jaccard(cand_fps, task.ast_fingerprints)) >= ast_jaccard_threshold:
            hits.append({"reason": "ast_winnow_overlap", "task_id": task.task_id, "pool": task.pool, "jaccard": round(ast_sim, 6)})
        if (sh_sim := _jaccard(cand_shingles, task.text_shingles)) >= shingle_jaccard_threshold:
            hits.append({"reason": "shingle_overlap", "task_id": task.task_id, "pool": task.pool, "jaccard": round(sh_sim, 6)})
        # Enforce spec >=18-token floor (and exact full-reference match when ref_toks < 18).
        for ref_toks in task.ref_blocks:
            if not budget.check_time(): break
            if len(ref_toks) >= MIN_SUBSEQ_FLOOR:
                req_len = min(effective_min, len(ref_toks))
                if _has_diverse_subsequence(cand_toks, ref_toks, req_len, budget=budget):
                    hits.append({"reason": "short_snippet_ast_match", "task_id": task.task_id, "pool": task.pool, "matched_tokens": req_len})
                    break
            elif len(ref_toks) >= 4 and _has_diverse_subsequence(cand_toks, ref_toks, len(ref_toks), budget=budget):
                hits.append({"reason": "short_snippet_ast_match", "task_id": task.task_id, "pool": task.pool, "matched_tokens": len(ref_toks)})
                break

    seen_oracle: set[tuple[str, str]] = set()
    for vname, vtext in all_views:
        if not budget.check_time(): break
        for ans, tid in index.all_oracle_answers.items():
            if ans in vtext and (tid, vname) not in seen_oracle:
                seen_oracle.add((tid, vname))
                hits.append({"reason": "encoded_oracle_leak" if vname not in {"view1_raw", "view2_nfkc"} else "oracle_answer_leak", "task_id": tid, "view": vname})

    scrub_findings = [
        f.to_dict() for f in scrub_text(
            candidate_text, private_oracle_answers=list(index.all_oracle_answers.keys()),
            private_prompts=index.all_private_texts, require_permissive_spdx=require_permissive_spdx,
            _precomputed_views=precomputed, _budget=budget,
        )
    ] if run_scrub else []
    if budget_hit or budget.exceeded:
        hits.append({"reason": "budget_exceeded", "task_id": "global", "pool": "guard"})
    clean = (not hits) and (not scrub_findings)
    return {
        "clean": clean, "contaminated": not clean, "hits": hits, "scrub_findings": scrub_findings,
        "token_count": len(next(iter(cand_by_lang.values()))), "fingerprint_count": len(next(iter(fps_by_lang.values()))),
    }
