/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   g2p_nrl_rules.c
 * @brief  The English letter-to-sound rules of NRL Report 7948 ("Automatic translation of
 *         English text to phonetics by means of letter-to-sound rules", Naval Research
 *         Laboratory, 1976), as tabled in John A. Wasser's public-domain english.c (1985).
 *         Rows are {left context, match, right context, ARPAbet-style output}; g2p_nrl.c
 *         matches them and maps the output to misaki symbols. Each letter's list ends with
 *         its catch-all rule; a NULL row ends a list.
 *
 * Context symbols: '#' one or more vowels, ':' zero or more consonants, '^' one consonant,
 * '.' a voiced consonant (B D V G J L M N R W Z), '%' a suffix (ER E ES ED ING ELY; right
 * context only), '+' a front vowel (E I Y), ' ' the word boundary.
 * One fix to the 1985 table: its "YUw" outputs (EW, EU, U, VIEW) read "yUW".
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "g2p_internal.h"

#define Anything ""
#define Nothing " "
#define Pause " "
#define Silent ""
#define END { NULL, NULL, NULL, NULL }

static const g2p_nrl_rule punct_rules[] =
{
    {Anything, " ", "'", Silent },
    {Anything, " ", Anything, Pause },
    {Anything, "-", Anything, Silent },
    {".", "'S", Anything, "z" },
    {"#:.E", "'S", Anything, "z" },
    {"#", "'S", Anything, "z" },
    {Anything, "'", Anything, Silent },
    {Anything, ",", Anything, Pause },
    {Anything, ".", Anything, Pause },
    {Anything, "?", Anything, Pause },
    {Anything, "!", Anything, Pause },
    END,
};

static const g2p_nrl_rule A_rules[] =
{
    {Anything, "A", Nothing, "AX" },
    {Nothing, "ARE", Nothing, "AAr" },
    {Nothing, "AR", "O", "AXr" },
    {Anything, "AR", "#", "EHr" },
    {"^", "AS", "#", "EYs" },
    {Anything, "A", "WA", "AX" },
    {Anything, "AW", Anything, "AO" },
    {" :", "ANY", Anything, "EHnIY" },
    {Anything, "A", "^+#", "EY" },
    {"#:", "ALLY", Anything, "AXlIY" },
    {Nothing, "AL", "#", "AXl" },
    {Anything, "AGAIN", Anything, "AXgEHn"},
    {"#:", "AG", "E", "IHj" },
    {Anything, "A", "^+:#", "AE" },
    {" :", "A", "^+ ", "EY" },
    {Anything, "A", "^%", "EY" },
    {Nothing, "ARR", Anything, "AXr" },
    {Anything, "ARR", Anything, "AEr" },
    {" :", "AR", Nothing, "AAr" },
    {Anything, "AR", Nothing, "ER" },
    {Anything, "AR", Anything, "AAr" },
    {Anything, "AIR", Anything, "EHr" },
    {Anything, "AI", Anything, "EY" },
    {Anything, "AY", Anything, "EY" },
    {Anything, "AU", Anything, "AO" },
    {"#:", "AL", Nothing, "AXl" },
    {"#:", "ALS", Nothing, "AXlz" },
    {Anything, "ALK", Anything, "AOk" },
    {Anything, "AL", "^", "AOl" },
    {" :", "ABLE", Anything, "EYbAXl"},
    {Anything, "ABLE", Anything, "AXbAXl"},
    {Anything, "ANG", "+", "EYnj" },
    {Anything, "A", Anything, "AE" },
    END,
};

static const g2p_nrl_rule B_rules[] =
{
    {Nothing, "BE", "^#", "bIH" },
    {Anything, "BEING", Anything, "bIYIHNG"},
    {Nothing, "BOTH", Nothing, "bOWTH" },
    {Nothing, "BUS", "#", "bIHz" },
    {Anything, "BUIL", Anything, "bIHl" },
    {Anything, "B", Anything, "b" },
    END,
};

static const g2p_nrl_rule C_rules[] =
{
    {Nothing, "CH", "^", "k" },
    {"^E", "CH", Anything, "k" },
    {Anything, "CH", Anything, "CH" },
    {" S", "CI", "#", "sAY" },
    {Anything, "CI", "A", "SH" },
    {Anything, "CI", "O", "SH" },
    {Anything, "CI", "EN", "SH" },
    {Anything, "C", "+", "s" },
    {Anything, "CK", Anything, "k" },
    {Anything, "COM", "%", "kAHm" },
    {Anything, "C", Anything, "k" },
    END,
};

static const g2p_nrl_rule D_rules[] =
{
    {"#:", "DED", Nothing, "dIHd" },
    {".E", "D", Nothing, "d" },
    {"#^:E", "D", Nothing, "t" },
    {Nothing, "DE", "^#", "dIH" },
    {Nothing, "DO", Nothing, "dUW" },
    {Nothing, "DOES", Anything, "dAHz" },
    {Nothing, "DOING", Anything, "dUWIHNG"},
    {Nothing, "DOW", Anything, "dAW" },
    {Anything, "DU", "A", "jUW" },
    {Anything, "D", Anything, "d" },
    END,
};

static const g2p_nrl_rule E_rules[] =
{
    {"#:", "E", Nothing, Silent },
    {"'^:", "E", Nothing, Silent },
    {" :", "E", Nothing, "IY" },
    {"#", "ED", Nothing, "d" },
    {"#:", "E", "D ", Silent },
    {Anything, "EV", "ER", "EHv" },
    {Anything, "E", "^%", "IY" },
    {Anything, "ERI", "#", "IYrIY" },
    {Anything, "ERI", Anything, "EHrIH" },
    {"#:", "ER", "#", "ER" },
    {Anything, "ER", "#", "EHr" },
    {Anything, "ER", Anything, "ER" },
    {Nothing, "EVEN", Anything, "IYvEHn"},
    {"#:", "E", "W", Silent },
    {"T", "EW", Anything, "UW" },
    {"S", "EW", Anything, "UW" },
    {"R", "EW", Anything, "UW" },
    {"D", "EW", Anything, "UW" },
    {"L", "EW", Anything, "UW" },
    {"Z", "EW", Anything, "UW" },
    {"N", "EW", Anything, "UW" },
    {"J", "EW", Anything, "UW" },
    {"TH", "EW", Anything, "UW" },
    {"CH", "EW", Anything, "UW" },
    {"SH", "EW", Anything, "UW" },
    {Anything, "EW", Anything, "yUW" },
    {Anything, "E", "O", "IY" },
    {"#:S", "ES", Nothing, "IHz" },
    {"#:C", "ES", Nothing, "IHz" },
    {"#:G", "ES", Nothing, "IHz" },
    {"#:Z", "ES", Nothing, "IHz" },
    {"#:X", "ES", Nothing, "IHz" },
    {"#:J", "ES", Nothing, "IHz" },
    {"#:CH", "ES", Nothing, "IHz" },
    {"#:SH", "ES", Nothing, "IHz" },
    {"#:", "E", "S ", Silent },
    {"#:", "ELY", Nothing, "lIY" },
    {"#:", "EMENT", Anything, "mEHnt" },
    {Anything, "EFUL", Anything, "fUHl" },
    {Anything, "EE", Anything, "IY" },
    {Anything, "EARN", Anything, "ERn" },
    {Nothing, "EAR", "^", "ER" },
    {Anything, "EAD", Anything, "EHd" },
    {"#:", "EA", Nothing, "IYAX" },
    {Anything, "EA", "SU", "EH" },
    {Anything, "EA", Anything, "IY" },
    {Anything, "EIGH", Anything, "EY" },
    {Anything, "EI", Anything, "IY" },
    {Nothing, "EYE", Anything, "AY" },
    {Anything, "EY", Anything, "IY" },
    {Anything, "EU", Anything, "yUW" },
    {Anything, "E", Anything, "EH" },
    END,
};

static const g2p_nrl_rule F_rules[] =
{
    {Anything, "FUL", Anything, "fUHl" },
    {Anything, "F", Anything, "f" },
    END,
};

static const g2p_nrl_rule G_rules[] =
{
    {Anything, "GIV", Anything, "gIHv" },
    {Nothing, "G", "I^", "g" },
    {Anything, "GE", "T", "gEH" },
    {"SU", "GGES", Anything, "gjEHs" },
    {Anything, "GG", Anything, "g" },
    {" B#", "G", Anything, "g" },
    {Anything, "G", "+", "j" },
    {Anything, "GREAT", Anything, "grEYt" },
    {"#", "GH", Anything, Silent },
    {Anything, "G", Anything, "g" },
    END,
};

static const g2p_nrl_rule H_rules[] =
{
    {Nothing, "HAV", Anything, "hAEv" },
    {Nothing, "HERE", Anything, "hIYr" },
    {Nothing, "HOUR", Anything, "AWER" },
    {Anything, "HOW", Anything, "hAW" },
    {Anything, "H", "#", "h" },
    {Anything, "H", Anything, Silent },
    END,
};

static const g2p_nrl_rule I_rules[] =
{
    {Nothing, "IN", Anything, "IHn" },
    {Nothing, "I", Nothing, "AY" },
    {Anything, "IN", "D", "AYn" },
    {Anything, "IER", Anything, "IYER" },
    {"#:R", "IED", Anything, "IYd" },
    {Anything, "IED", Nothing, "AYd" },
    {Anything, "IEN", Anything, "IYEHn" },
    {Anything, "IE", "T", "AYEH" },
    {" :", "I", "%", "AY" },
    {Anything, "I", "%", "IY" },
    {Anything, "IE", Anything, "IY" },
    {Anything, "I", "^+:#", "IH" },
    {Anything, "IR", "#", "AYr" },
    {Anything, "IZ", "%", "AYz" },
    {Anything, "IS", "%", "AYz" },
    {Anything, "I", "D%", "AY" },
    {"+^", "I", "^+", "IH" },
    {Anything, "I", "T%", "AY" },
    {"#^:", "I", "^+", "IH" },
    {Anything, "I", "^+", "AY" },
    {Anything, "IR", Anything, "ER" },
    {Anything, "IGH", Anything, "AY" },
    {Anything, "ILD", Anything, "AYld" },
    {Anything, "IGN", Nothing, "AYn" },
    {Anything, "IGN", "^", "AYn" },
    {Anything, "IGN", "%", "AYn" },
    {Anything, "IQUE", Anything, "IYk" },
    {Anything, "I", Anything, "IH" },
    END,
};

static const g2p_nrl_rule J_rules[] =
{
    {Anything, "J", Anything, "j" },
    END,
};

static const g2p_nrl_rule K_rules[] =
{
    {Nothing, "K", "N", Silent },
    {Anything, "K", Anything, "k" },
    END,
};

static const g2p_nrl_rule L_rules[] =
{
    {Anything, "LO", "C#", "lOW" },
    {"L", "L", Anything, Silent },
    {"#^:", "L", "%", "AXl" },
    {Anything, "LEAD", Anything, "lIYd" },
    {Anything, "L", Anything, "l" },
    END,
};

static const g2p_nrl_rule M_rules[] =
{
    {Anything, "MOV", Anything, "mUWv" },
    {Anything, "M", Anything, "m" },
    END,
};

static const g2p_nrl_rule N_rules[] =
{
    {"E", "NG", "+", "nj" },
    {Anything, "NG", "R", "NGg" },
    {Anything, "NG", "#", "NGg" },
    {Anything, "NGL", "%", "NGgAXl"},
    {Anything, "NG", Anything, "NG" },
    {Anything, "NK", Anything, "NGk" },
    {Nothing, "NOW", Nothing, "nAW" },
    {Anything, "N", Anything, "n" },
    END,
};

static const g2p_nrl_rule O_rules[] =
{
    {Anything, "OF", Nothing, "AXv" },
    {Anything, "OROUGH", Anything, "EROW" },
    {"#:", "OR", Nothing, "ER" },
    {"#:", "ORS", Nothing, "ERz" },
    {Anything, "OR", Anything, "AOr" },
    {Nothing, "ONE", Anything, "wAHn" },
    {Anything, "OW", Anything, "OW" },
    {Nothing, "OVER", Anything, "OWvER" },
    {Anything, "OV", Anything, "AHv" },
    {Anything, "O", "^%", "OW" },
    {Anything, "O", "^EN", "OW" },
    {Anything, "O", "^I#", "OW" },
    {Anything, "OL", "D", "OWl" },
    {Anything, "OUGHT", Anything, "AOt" },
    {Anything, "OUGH", Anything, "AHf" },
    {Nothing, "OU", Anything, "AW" },
    {"H", "OU", "S#", "AW" },
    {Anything, "OUS", Anything, "AXs" },
    {Anything, "OUR", Anything, "AOr" },
    {Anything, "OULD", Anything, "UHd" },
    {"^", "OU", "^L", "AH" },
    {Anything, "OUP", Anything, "UWp" },
    {Anything, "OU", Anything, "AW" },
    {Anything, "OY", Anything, "OY" },
    {Anything, "OING", Anything, "OWIHNG"},
    {Anything, "OI", Anything, "OY" },
    {Anything, "OOR", Anything, "AOr" },
    {Anything, "OOK", Anything, "UHk" },
    {Anything, "OOD", Anything, "UHd" },
    {Anything, "OO", Anything, "UW" },
    {Anything, "O", "E", "OW" },
    {Anything, "O", Nothing, "OW" },
    {Anything, "OA", Anything, "OW" },
    {Nothing, "ONLY", Anything, "OWnlIY"},
    {Nothing, "ONCE", Anything, "wAHns" },
    {Anything, "ON'T", Anything, "OWnt" },
    {"C", "O", "N", "AA" },
    {Anything, "O", "NG", "AO" },
    {"^:", "O", "N", "AH" },
    {"I", "ON", Anything, "AXn" },
    {"#:", "ON", Nothing, "AXn" },
    {"#^", "ON", Anything, "AXn" },
    {Anything, "O", "ST ", "OW" },
    {Anything, "OF", "^", "AOf" },
    {Anything, "OTHER", Anything, "AHDHER"},
    {Anything, "OSS", Nothing, "AOs" },
    {"#^:", "OM", Anything, "AHm" },
    {Anything, "O", Anything, "AA" },
    END,
};

static const g2p_nrl_rule P_rules[] =
{
    {Anything, "PH", Anything, "f" },
    {Anything, "PEOP", Anything, "pIYp" },
    {Anything, "POW", Anything, "pAW" },
    {Anything, "PUT", Nothing, "pUHt" },
    {Anything, "P", Anything, "p" },
    END,
};

static const g2p_nrl_rule Q_rules[] =
{
    {Anything, "QUAR", Anything, "kwAOr" },
    {Anything, "QU", Anything, "kw" },
    {Anything, "Q", Anything, "k" },
    END,
};

static const g2p_nrl_rule R_rules[] =
{
    {Nothing, "RE", "^#", "rIY" },
    {Anything, "R", Anything, "r" },
    END,
};

static const g2p_nrl_rule S_rules[] =
{
    {Anything, "SH", Anything, "SH" },
    {"#", "SION", Anything, "ZHAXn" },
    {Anything, "SOME", Anything, "sAHm" },
    {"#", "SUR", "#", "ZHER" },
    {Anything, "SUR", "#", "SHER" },
    {"#", "SU", "#", "ZHUW" },
    {"#", "SSU", "#", "SHUW" },
    {"#", "SED", Nothing, "zd" },
    {"#", "S", "#", "z" },
    {Anything, "SAID", Anything, "sEHd" },
    {"^", "SION", Anything, "SHAXn" },
    {Anything, "S", "S", Silent },
    {".", "S", Nothing, "z" },
    {"#:.E", "S", Nothing, "z" },
    {"#^:##", "S", Nothing, "z" },
    {"#^:#", "S", Nothing, "s" },
    {"U", "S", Nothing, "s" },
    {" :#", "S", Nothing, "z" },
    {Nothing, "SCH", Anything, "sk" },
    {Anything, "S", "C+", Silent },
    {"#", "SM", Anything, "zm" },
    {"#", "SN", "'", "zAXn" },
    {Anything, "S", Anything, "s" },
    END,
};

static const g2p_nrl_rule T_rules[] =
{
    {Nothing, "THE", Nothing, "DHAX" },
    {Anything, "TO", Nothing, "tUW" },
    {Anything, "THAT", Nothing, "DHAEt" },
    {Nothing, "THIS", Nothing, "DHIHs" },
    {Nothing, "THEY", Anything, "DHEY" },
    {Nothing, "THERE", Anything, "DHEHr" },
    {Anything, "THER", Anything, "DHER" },
    {Anything, "THEIR", Anything, "DHEHr" },
    {Nothing, "THAN", Nothing, "DHAEn" },
    {Nothing, "THEM", Nothing, "DHEHm" },
    {Anything, "THESE", Nothing, "DHIYz" },
    {Nothing, "THEN", Anything, "DHEHn" },
    {Anything, "THROUGH", Anything, "THrUW" },
    {Anything, "THOSE", Anything, "DHOWz" },
    {Anything, "THOUGH", Nothing, "DHOW" },
    {Nothing, "THUS", Anything, "DHAHs" },
    {Anything, "TH", Anything, "TH" },
    {"#:", "TED", Nothing, "tIHd" },
    {"S", "TI", "#N", "CH" },
    {Anything, "TI", "O", "SH" },
    {Anything, "TI", "A", "SH" },
    {Anything, "TIEN", Anything, "SHAXn" },
    {Anything, "TUR", "#", "CHER" },
    {Anything, "TU", "A", "CHUW" },
    {Nothing, "TWO", Anything, "tUW" },
    {Anything, "T", Anything, "t" },
    END,
};

static const g2p_nrl_rule U_rules[] =
{
    {Nothing, "UN", "I", "yUWn" },
    {Nothing, "UN", Anything, "AHn" },
    {Nothing, "UPON", Anything, "AXpAOn"},
    {"T", "UR", "#", "UHr" },
    {"S", "UR", "#", "UHr" },
    {"R", "UR", "#", "UHr" },
    {"D", "UR", "#", "UHr" },
    {"L", "UR", "#", "UHr" },
    {"Z", "UR", "#", "UHr" },
    {"N", "UR", "#", "UHr" },
    {"J", "UR", "#", "UHr" },
    {"TH", "UR", "#", "UHr" },
    {"CH", "UR", "#", "UHr" },
    {"SH", "UR", "#", "UHr" },
    {Anything, "UR", "#", "yUHr" },
    {Anything, "UR", Anything, "ER" },
    {Anything, "U", "^ ", "AH" },
    {Anything, "U^^", Anything, "AH" },
    {Anything, "UY", Anything, "AY" },
    {" G", "U", "#", Silent },
    {"G", "U", "%", Silent },
    {"G", "U", "#", "w" },
    {"#N", "U", Anything, "yUW" },
    {"T", "U", Anything, "UW" },
    {"S", "U", Anything, "UW" },
    {"R", "U", Anything, "UW" },
    {"D", "U", Anything, "UW" },
    {"L", "U", Anything, "UW" },
    {"Z", "U", Anything, "UW" },
    {"N", "U", Anything, "UW" },
    {"J", "U", Anything, "UW" },
    {"TH", "U", Anything, "UW" },
    {"CH", "U", Anything, "UW" },
    {"SH", "U", Anything, "UW" },
    {Anything, "U", Anything, "yUW" },
    END,
};

static const g2p_nrl_rule V_rules[] =
{
    {Anything, "VIEW", Anything, "vyUW" },
    {Anything, "V", Anything, "v" },
    END,
};

static const g2p_nrl_rule W_rules[] =
{
    {Nothing, "WERE", Anything, "wER" },
    {Anything, "WA", "S", "wAA" },
    {Anything, "WA", "T", "wAA" },
    {Anything, "WERE", Anything, "WHEHr" },
    {Anything, "WHAT", Anything, "WHAAt" },
    {Anything, "WHOL", Anything, "hOWl" },
    {Anything, "WHO", Anything, "hUW" },
    {Anything, "WH", Anything, "WH" },
    {Anything, "WAR", Anything, "wAOr" },
    {Anything, "WOR", "^", "wER" },
    {Anything, "WR", Anything, "r" },
    {Anything, "W", Anything, "w" },
    END,
};

static const g2p_nrl_rule X_rules[] =
{
    {Anything, "X", Anything, "ks" },
    END,
};

static const g2p_nrl_rule Y_rules[] =
{
    {Anything, "YOUNG", Anything, "yAHNG" },
    {Nothing, "YOU", Anything, "yUW" },
    {Nothing, "YES", Anything, "yEHs" },
    {Nothing, "Y", Anything, "y" },
    {"#^:", "Y", Nothing, "IY" },
    {"#^:", "Y", "I", "IY" },
    {" :", "Y", Nothing, "AY" },
    {" :", "Y", "#", "AY" },
    {" :", "Y", "^+:#", "IH" },
    {" :", "Y", "^#", "AY" },
    {Anything, "Y", Anything, "IH" },
    END,
};

static const g2p_nrl_rule Z_rules[] =
{
    {Anything, "Z", Anything, "z" },
    END,
};

/* Index 0: punctuation and the boundary; 1..26: A..Z. */
const g2p_nrl_rule *const g2p_nrl_rules[27] = {
    punct_rules, A_rules, B_rules, C_rules, D_rules, E_rules, F_rules, G_rules, H_rules,
    I_rules, J_rules, K_rules, L_rules, M_rules, N_rules, O_rules, P_rules, Q_rules, R_rules,
    S_rules, T_rules, U_rules, V_rules, W_rules, X_rules, Y_rules, Z_rules,
};
