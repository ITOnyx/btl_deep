"""
Module: src.serve.parser_v3
Parser v3 = Parser v2.1 (đóng băng, không sửa) + bổ sung từ vựng loại sản phẩm (inference-only, Luật 1).
Dùng cho cfg_v5_11 (DEV SET: từ vựng bổ sung được rút ra sau khi xem lỗi trên tập dev).
"""
import re
import unicodedata
from typing import Dict, List, Set, Tuple

from src.serve.parser_v2_conf import VietnameseQueryParserV2Conf, _damerau_levenshtein_le1
from src.serve.parser_v2 import (
    ARTICLE_TYPE_LEXICON_V2,
    HOMOGRAPH_COLOUR_TOKENS,
    PROTECTED_NON_COLOUR_PHRASES,
    remove_diacritics,
    VietnameseQueryParserV2,
    _compile_dual_patterns,
    _has_diacritics,
)
from src.serve.taxonomy import match_query_taxonomy, product_keyword_spans
from src.serve.vn_text import normalize_query, span_compatible, strip_keep_len

PARSER_VERSION = "v3.0-dev"

ARTICLE_TYPE_EXTRA: Dict[str, List[str]] = {
    "Sports Shoes": ["giày thể dục", "giày đá banh"],
    "Tshirts": ["áo cộc tay", "áo cộc"],
    "Formal Shoes": ["giày chú rể"],
    "Trousers": ["quần công sở"],
    "Necklace and Chains": ["dây chuyền"],
    "Briefs": ["quần lót"],
    "Night suits": ["bộ pijama", "pijama", "pyjama"],
    "Flip Flops": ["dép lào"],
    "Heels": ["giày gót nhọn", "gót nhọn"],
    "Casual Shoes": ["giày đi chơi", "giày mọi", "giày sneaker"],
}


# Cụm chuyển nhãn: "ví cầm tay" là Clutches trong catalog (không phải Wallets)
ARTICLE_TYPE_MOVE = {"ví cầm tay": ("Wallets", "Clutches")}


# "xanh đậm" bị v2 che (PROTECTED_NON_COLOUR_PHRASES) nên không ra màu; v3 coi là Blue.
_DARK_BLUE_RE = re.compile(r"(?<!\w)xanh dam(?!\w)")
# "tất cả" (= all) không phải "tất" (Socks)
_TAT_CA_RE = re.compile(r"(?<!\w)tat ca(?!\w)")

# "giống vậy"/"như vậy" (kể cả gõ không dấu 'giong vay') không phải "váy" (Dresses)
_VAY_PHRASES = [(re.compile(rf"(?<!\w){re.escape(strip_keep_len(ph))}(?!\w)"), ph)
                for ph in ("giống vậy", "như vậy", "vậy thì")]

# "nam" trong địa danh không phải giới tính Men ('hàng việt nam', 'áo miền nam')
_PLACE_NAM = [(re.compile(rf"(?<!\w){re.escape(strip_keep_len(ph))}(?!\w)"), ph)
              for ph in ("việt nam", "miền nam", "phương nam")]
# 'xanh' đứng riêng (các cụm 'xanh lá', 'xanh navy'... đã được v2 khớp trước nên không tới bước này)
_XANH_RE = re.compile(r"(?<!\w)xanh(?!\w)")
_MAU_XANH_RE = re.compile(r"(?<!\w)mau xanh(?!\w)")
# Từ chức năng tiếng Việt (dạng bỏ dấu, >= 4 ký tự) không bao giờ được coi là lỗi gõ của từ khóa sản phẩm
_FUZZY_STOPWORDS_RE = re.compile(
    r"(?<!\w)(khong|nhung|phai|duoc|trong|ngoai|giong|nhieu|nguoi|sang|thanh|nhat|hoac|cung|nhu|theo|voi|minh|muon|can|tim)(?!\w)")
_MEN_EVIDENCE_RE = re.compile(r"(?<!\w)(nam|dan ong|phai manh|con trai)(?!\w)")
# Từ phủ định đứng ngay trước màu (cho phép xen 'phải', 'là', 'màu'): 'không phải màu đen', 'trừ đỏ'.
# Không dùng 'dung' (đừng/dùng trùng nhau khi gõ không dấu).
_NEG_CUE_RE = re.compile(r"(?<!\w)(khong|ngoai tru|tru)(?: phai)?(?: la)?(?: mau)? $")
_NEG_CUE_FORMS = {"khong": "không", "ngoai tru": "ngoại trừ", "tru": "trừ"}
# Phủ định giới tính: 'không phải cho nam', 'không dành cho nữ', 'trừ nam'
_NEG_GENDER_CUE_RE = re.compile(r"(?<!\w)(khong|ngoai tru|tru)(?: phai)?(?: la)?(?: danh)?(?: cho)?(?: do)? $")

# Cụm có chữ màu đơn âm nhưng không phải màu (v2 nhận màu khi chữ đứng sau danh từ sản phẩm)
_NON_COLOUR_PHRASES = [(re.compile(rf"(?<!\w){re.escape(strip_keep_len(ph))}(?!\w)"), ph)
                       for ph in ("cam kết", "trang trí", "trang sức", "trang nhã", "đen đủi", "bạc màu")]


def build_lexicon() -> Dict[str, List[str]]:
    lex = {k: list(v) for k, v in ARTICLE_TYPE_LEXICON_V2.items()}
    for phrase, (src, dst) in ARTICLE_TYPE_MOVE.items():
        if phrase in lex.get(src, []):
            lex[src].remove(phrase)
        lex.setdefault(dst, [])
        if phrase not in lex[dst]:
            lex[dst].append(phrase)
    for k, v in ARTICLE_TYPE_EXTRA.items():
        cur = lex.setdefault(k, [])
        cur.extend(x for x in v if x not in cur)
    return lex


class VietnameseQueryParserV3(VietnameseQueryParserV2Conf):
    """v2.1 + từ vựng bổ sung + khớp mờ (sai 1 ký tự) khi không nhận ra loại/màu (DEV SET)."""

    def __init__(self, fuzzy: bool = True) -> None:
        super().__init__()
        self.fuzzy = fuzzy
        lex = build_lexicon()
        self.article_acc, self.article_unacc = _compile_dual_patterns(lex)
        # (label, kw bỏ dấu) -> các dạng có dấu, để kiểm tra span khi truy vấn có dấu
        self._kw_accented: Dict[Tuple[str, str], Set[str]] = {}
        for label, kws in lex.items():
            for kw in kws:
                kw_low = unicodedata.normalize("NFC", re.sub(r"\s+", " ", kw.lower()).strip())
                self._kw_accented.setdefault((label, remove_diacritics(kw_low)), set()).add(kw_low)
        # Cụm bảo vệ của v2 theo dạng bỏ dấu -> các dạng có dấu (nếu có), để chỉ che khi tương thích dấu
        prot: Dict[str, Set[str]] = {}
        for ph in PROTECTED_NON_COLOUR_PHRASES:
            ph_low = unicodedata.normalize("NFC", re.sub(r"\s+", " ", ph.lower()).strip())
            prot.setdefault(remove_diacritics(ph_low), set()).add(ph_low)
        self._protected_acc = [
            (re.compile(rf"(?<!\w){re.escape(norm)}(?!\w)"), {f for f in forms if f != norm} or forms)
            for norm, forms in prot.items()
        ]
        # (label, màu bỏ dấu) -> các dạng có dấu, để xác định vị trí màu trong câu
        self._colour_accented: Dict[Tuple[str, str], Set[str]] = {}
        for _, label, kw_low, _ in self.colour_acc:
            self._colour_accented.setdefault((label, remove_diacritics(kw_low)), set()).add(kw_low)
        self._fuzzy_article_kws = []
        for label, kws in lex.items():
            for kw in kws:
                kwn = remove_diacritics(kw)
                if len(kwn) >= 7 and kwn not in HOMOGRAPH_COLOUR_TOKENS:
                    self._fuzzy_article_kws.append((kwn, label))

    def _span_matches_kw(self, orig_span: str, label: str, kw_norm: str, allow_context: bool = False) -> bool:
        return any(span_compatible(orig_span, kw_acc, allow_context=allow_context)
                   for kw_acc in self._kw_accented.get((label, kw_norm), ()))

    @staticmethod
    def _mask_phrase(q_low: str, q_strip: str, phrase_re, phrase_acc: str):
        """Che các span khớp phrase (tương thích dấu). Trả về (chuỗi đã che, vị trí đầu tiên hoặc -1)."""
        first = -1
        for m in phrase_re.finditer(q_strip):
            if span_compatible(q_low[m.start():m.end()], phrase_acc):
                first = m.start() if first < 0 else first
                q_strip = q_strip[:m.start()] + " " * (m.end() - m.start()) + q_strip[m.end():]
        return q_strip, first

    def _has_label_kw(self, q_low: str, masked: str, label: str) -> bool:
        """Còn bằng chứng cho `label` trong chuỗi đã che không: khớp từ khóa dài trước (như v2),
        từng pattern một, có kiểm tra dấu. Vd. 'chan vay' là Skirts nên 'vay' trong đó không tính
        là Dresses; 'váy đậm' không khớp 'váy đầm' nhưng vẫn khớp 'váy'."""
        for pat, lab, kw_norm, _ in self.article_unacc:
            for m in pat.finditer(masked):
                if self._span_matches_kw(q_low[m.start():m.end()], lab, kw_norm):
                    if lab == label:
                        return True
                    masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
        return False

    def _colour_pos(self, q_low: str, label: str, q_strip: str = None) -> int:
        """Vị trí đầu tiên của màu `label` trong câu: bỏ qua cụm bảo vệ của v2 ('bộ đồ', 'đi đến'...)
        và các span không tương thích dấu ('đồ' không phải 'đỏ', 'đến' không phải 'đen').
        q_strip: chuỗi bỏ dấu đã che sẵn một số cụm (mặc định: strip_keep_len(q_low)).
        Trả về len(q_low) + 1 nếu không thấy màu."""
        q_strip = strip_keep_len(q_low) if q_strip is None else q_strip
        for ppat, forms in self._protected_acc:
            for m in ppat.finditer(q_strip):
                if any(span_compatible(q_low[m.start():m.end()], f) for f in forms):
                    q_strip = q_strip[:m.start()] + " " * (m.end() - m.start()) + q_strip[m.end():]
        best = len(q_low) + 1
        for pat, lab, kw_norm, _ in self.colour_unacc:
            if lab != label:
                continue
            accs = self._colour_accented.get((lab, kw_norm), {kw_norm})
            for m in pat.finditer(q_strip):
                if m.start() < best and any(span_compatible(q_low[m.start():m.end()], k) for k in accs):
                    best = m.start()
        return best

    def _post_fix(self, q_low: str, res: Dict) -> str:
        """Sửa các cụm v2 hiểu sai; trả về chuỗi bỏ dấu đã che các cụm đó (dùng cho bước khớp sau).
        - 'xanh đậm'/'xanh dam' -> màu Blue (v2 che cụm này nên không nhận màu), và bỏ 'Dresses'
          nếu chữ 'dam' duy nhất trong truy vấn nằm trong cụm này.
        - 'tất cả' -> bỏ 'Socks' nếu chữ 'tất' duy nhất nằm trong cụm này."""
        q_strip = strip_keep_len(q_low)
        masked, blue_at = self._mask_phrase(q_low, q_strip, _DARK_BLUE_RE, "xanh đậm")
        if blue_at >= 0:
            if "Blue" not in res["baseColour"]:
                # Sắp lại toàn bộ danh sách màu theo vị trí xuất hiện (màu đầu tiên là màu đích khi xếp hạng)
                pos = {c: self._colour_pos(q_low, c) for c in res["baseColour"]}
                pos["Blue"] = min(pos.get("Blue", blue_at), blue_at)
                res["baseColour"] = sorted(res["baseColour"] + ["Blue"], key=lambda c: pos[c])
            if "Dresses" in res["articleType"] and not self._has_label_kw(q_low, masked, "Dresses"):
                res["articleType"].remove("Dresses")
        masked, tat_at = self._mask_phrase(q_low, masked, _TAT_CA_RE, "tất cả")
        if tat_at >= 0 and "Socks" in res["articleType"] and not self._has_label_kw(q_low, masked, "Socks"):
            res["articleType"].remove("Socks")
        vay_hit = False
        for pat, ph in _VAY_PHRASES:
            masked, at = self._mask_phrase(q_low, masked, pat, ph)
            vay_hit = vay_hit or at >= 0
        if vay_hit and "Dresses" in res["articleType"] and not self._has_label_kw(q_low, masked, "Dresses"):
            res["articleType"].remove("Dresses")
        self._fix_place_gender(q_low, res)
        self._fix_colours(q_low, res)
        return masked

    def _standalone_colour(self, q_low: str, res: Dict) -> List[str]:
        """Màu đơn âm đứng ngay sau một từ sản phẩm chung mà v2 không coi là danh từ
        ('áo cam', 'ao be', 'giày kem'), và 'xanh' đứng riêng = Blue ('quần jean xanh').

        Chặt hơn v2 để tránh dương tính giả:
        - chữ màu phải gõ ĐÚNG dạng màu ('cam', 'be', 'xanh'); truy vấn có dấu thì 'cảm', 'bé' không tính;
        - phải đứng ngay sau một từ khóa sản phẩm khớp chặt (cách nhau tối đa 1 chữ, vd. 'áo thun nam cam'
          không tính nhưng 'áo cam', 'quần jean xanh' tính), không nằm trong từ khóa sản phẩm
          ('kem chống nắng'), cụm bảo vệ của v2 hay cụm không phải màu ('cam kết');
        - không nằm trong span giới tính ('bé trai')."""
        spans = product_keyword_spans(q_low)
        if not spans:
            return []
        has_dia = _has_diacritics(q_low)
        q_strip = strip_keep_len(q_low)
        for ppat, forms in self._protected_acc:
            for m in ppat.finditer(q_strip):
                if any(span_compatible(q_low[m.start():m.end()], f) for f in forms):
                    q_strip = q_strip[:m.start()] + " " * (m.end() - m.start()) + q_strip[m.end():]
        for pat, ph in _NON_COLOUR_PHRASES:
            q_strip, _ = self._mask_phrase(q_low, q_strip, pat, ph)
        for s, e in spans:
            q_strip = q_strip[:s] + " " * (e - s) + q_strip[e:]
        for pat, _lab, _kw, _ in self.gender_unacc:
            q_strip = pat.sub(lambda m: " " * (m.end() - m.start()), q_strip)

        candidates = [(pat, lab, kw) for pat, lab, kw, _ in self.colour_unacc if kw in HOMOGRAPH_COLOUR_TOKENS]
        candidates.append((_XANH_RE, "Blue", "xanh"))
        found: List[Tuple[int, str]] = []
        for pat, lab, kw in candidates:
            forms = self._colour_accented.get((lab, kw), set()) | ({kw} if kw == "xanh" else set())
            for m in pat.finditer(q_strip):
                tok = q_low[m.start():m.end()]
                if has_dia and tok not in forms:
                    continue
                # ngay sau từ khóa sản phẩm: giữa hai bên chỉ có tối đa 1 chữ
                gap_ok = any(e <= m.start() and len(q_low[e:m.start()].split()) <= 1 for _, e in spans)
                if gap_ok and lab not in (l for _, l in found):
                    found.append((m.start(), lab))
        return [lab for _, lab in sorted(found)]

    def _mask_article_spans(self, q_low: str, q_strip: str) -> str:
        """Che các span khớp từ khóa loại sản phẩm (dài trước, tương thích dấu)."""
        for pat, lab, kw_norm, _ in self.article_unacc:
            for m in pat.finditer(q_strip):
                if self._span_matches_kw(q_low[m.start():m.end()], lab, kw_norm):
                    q_strip = q_strip[:m.start()] + " " * (m.end() - m.start()) + q_strip[m.end():]
        return q_strip

    def _fix_place_gender(self, q_low: str, res: Dict) -> None:
        """Bỏ Men nếu mọi chữ 'nam' trong câu đều thuộc địa danh ('giày hàng việt nam');
        'giày nam việt nam' vẫn là Men."""
        if res.get("gender") != "Men":
            return
        q_strip = strip_keep_len(q_low)
        hit = False
        for pat, ph in _PLACE_NAM:
            q_strip, at = self._mask_phrase(q_low, q_strip, pat, ph)
            hit = hit or at >= 0
        if hit and not _MEN_EVIDENCE_RE.search(q_strip):
            res["gender"] = None

    def _fix_colours(self, q_low: str, res: Dict) -> None:
        """- Bỏ màu chỉ xuất hiện trong cụm không phải màu ('cam kết', 'trang trí').
        - Sắp màu theo thứ tự xuất hiện trong câu: màu đầu tiên là màu đích khi xếp hạng
          ('áo khoác đen trắng' -> Black trước White)."""
        cols = res.get("baseColour") or []
        if not cols:
            return
        q_strip = strip_keep_len(q_low)
        masked, hit = q_strip, False
        for pat, ph in _NON_COLOUR_PHRASES:
            for m in pat.finditer(masked):
                if masked[max(0, m.start() - 4):m.start()] == "mau ":
                    continue  # 'màu cam kết hợp trắng': 'màu cam' vẫn là màu
                if span_compatible(q_low[m.start():m.end()], ph):
                    hit = True
                    masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
        not_found = len(q_low) + 1
        if hit:
            # chỉ bỏ màu có bằng chứng trong câu gốc nhưng mất hết bằng chứng sau khi che cụm
            cols = [c for c in cols
                    if self._colour_pos(q_low, c) == not_found or self._colour_pos(q_low, c, masked) != not_found]
        if len(cols) > 1:
            # Vị trí màu tính ngoài tên sản phẩm: 'quần kaki nam màu be' -> 'kaki' thuộc 'quần kaki',
            # màu đích là be. Màu chỉ có trong tên sản phẩm xếp sau các màu nêu riêng.
            art_masked = self._mask_article_spans(q_low, q_strip)
            pos = {}
            for c in cols:
                p_out = self._colour_pos(q_low, c, art_masked)
                pos[c] = p_out if p_out != not_found else not_found + self._colour_pos(q_low, c)
            if "Blue" in pos:  # 'xanh đậm' bị v2 che nên _colour_pos không thấy; lấy vị trí của cụm
                _, blue_at = self._mask_phrase(q_low, q_strip, _DARK_BLUE_RE, "xanh đậm")
                if blue_at >= 0:
                    pos["Blue"] = min(pos["Blue"], blue_at)
            cols = sorted(cols, key=lambda c: pos[c])  # sort ổn định: màu không định vị được giữ thứ tự cũ, xếp cuối
        res["baseColour"] = cols

    def _add_paired_xanh(self, q_low: str, res: Dict) -> None:
        """'xanh' đứng riêng ngay cạnh một màu khác ('áo sọc xanh trắng', 'trắng xanh', 'xanh và trắng') là Blue.
        Các cụm 'xanh lá', 'xanh navy'... đã được v2 nhận thành màu riêng nên bị che trước khi xét."""
        q_strip = strip_keep_len(q_low)
        spans = []  # vị trí các từ màu đã nhận (tương thích dấu)
        for pat, lab, kw_norm, _ in self.colour_unacc:  # dài trước
            accs = self._colour_accented.get((lab, kw_norm), {kw_norm})
            for m in pat.finditer(q_strip):
                if any(span_compatible(q_low[m.start():m.end()], k) for k in accs):
                    spans.append((m.start(), m.end()))
                    q_strip = q_strip[:m.start()] + " " * (m.end() - m.start()) + q_strip[m.end():]
        if not spans:
            return
        has_dia = _has_diacritics(q_low)
        for m in _XANH_RE.finditer(q_strip):
            if has_dia and q_low[m.start():m.end()] != "xanh":
                continue
            near = any(len(q_low[e:m.start()].split()) <= 1 for s, e in spans if e <= m.start()) or \
                any(len(q_low[m.end():s].split()) <= 1 for s, e in spans if s >= m.end())
            if near:
                pos = {c: self._colour_pos(q_low, c) for c in res["baseColour"]}
                pos["Blue"] = m.start()
                res["baseColour"] = sorted(res["baseColour"] + ["Blue"], key=lambda c: pos[c])
                return

    def _negated_colours(self, q_low: str) -> Tuple[Set[str], Set[str]]:
        """Màu đứng ngay sau từ phủ định ('không phải màu đen', 'không đen', 'trừ màu đỏ', 'ngoại trừ đỏ').
        Trả về (màu bị phủ định, màu được nêu khẳng định ở chỗ khác trong câu)."""
        q_strip = strip_keep_len(q_low)
        neg, pos = set(), set()
        cands = [(pat, lab, kw) for pat, lab, kw, _ in self.colour_unacc] + [(_XANH_RE, "Blue", "xanh")]
        for pat, lab, kw in cands:
            forms = self._colour_accented.get((lab, kw), set()) | ({kw} if kw == "xanh" else set())
            for m in pat.finditer(q_strip):
                if _has_diacritics(q_low) and not any(span_compatible(q_low[m.start():m.end()], f) for f in forms):
                    continue
                c = _NEG_CUE_RE.search(q_strip[:m.start()])
                if c and span_compatible(q_low[c.start(1):c.end(1)], _NEG_CUE_FORMS[c.group(1)]):
                    neg.add(lab)
                else:
                    pos.add(lab)
        return neg, pos

    @staticmethod
    def _fuzzy_match_phrases(q_norm: str, kw_list: List[Tuple[str, str]]) -> List[str]:
        """Như v2 nhưng token lệch phải giữ chữ cái đầu (hoặc chỉ đảo 2 chữ đầu: 'htun', 'igay').
        Lỗi gõ thật hiếm khi sai chữ đầu; bỏ điều kiện này thì 'patches' thành 'watches',
        'năng động' thành 'vàng đồng', 'dành' thành 'cánh'."""
        def head_ok(a: str, b: str) -> bool:
            return a[:1] == b[:1] or (len(a) > 1 and len(b) > 1 and a[0] == b[1] and a[1] == b[0])

        tokens = re.findall(r"\w+", q_norm)
        found: List[str] = []
        for kwn, label in kw_list:
            kw_toks = kwn.split()
            n_kw = len(kw_toks)
            if n_kw == 1:
                if any(len(t) >= 7 and head_ok(t, kwn) and _damerau_levenshtein_le1(t, kwn) for t in tokens):
                    if label not in found:
                        found.append(label)
            elif len(tokens) >= n_kw:
                for i in range(len(tokens) - n_kw + 1):
                    cand = tokens[i:i + n_kw]
                    diff = [k for k in range(n_kw) if cand[k] != kw_toks[k]]
                    if len(diff) == 1:
                        dk = diff[0]
                        if (len(cand[dk]) >= 4 and len(kw_toks[dk]) >= 4 and head_ok(cand[dk], kw_toks[dk])
                                and _damerau_levenshtein_le1(cand[dk], kw_toks[dk])):
                            if label not in found:
                                found.append(label)
                            break
        return found

    def _negated_gender(self, q_low: str) -> Tuple[Set[str], Set[str]]:
        """Giới tính đứng sau từ phủ định ('không phải cho nam', 'không dành cho nữ', 'trừ nam')."""
        q_strip = strip_keep_len(q_low)
        neg, pos = set(), set()
        for pat, lab, kw, _ in self.gender_unacc:
            for m in pat.finditer(q_strip):
                c = _NEG_GENDER_CUE_RE.search(q_strip[:m.start()])
                if c and span_compatible(q_low[c.start(1):c.end(1)], _NEG_CUE_FORMS[c.group(1)]):
                    neg.add(lab)
                else:
                    pos.add(lab)
        return neg, pos

    def parse(self, query: str):
        res = VietnameseQueryParserV2.parse(self, query)
        res = self._parse_v3(query, res)
        q_low = normalize_query(query)
        # Phủ định màu: màu chỉ xuất hiện sau từ phủ định không phải màu đích, ghi vào neg_baseColour để xếp hạng trừ điểm
        neg, pos = self._negated_colours(q_low)
        neg -= pos
        if neg:
            res["baseColour"] = [c for c in res["baseColour"] if c not in neg]
            res["neg_baseColour"] = sorted(neg)
        # Phủ định giới tính: tương tự, ghi vào neg_gender
        gneg, gpos = self._negated_gender(q_low)
        gneg -= gpos
        if gneg:
            if res.get("gender") in gneg:
                res["gender"] = next(iter(gpos), None)
            res["neg_gender"] = sorted(gneg)
        return res

    def _parse_v3(self, query: str, res: Dict):
        q_low = normalize_query(query)
        masked = self._post_fix(q_low, res)
        if not res["articleType"]:
            # Truy vấn trộn có dấu/không dấu ("quan đùi", "giày chú rể" gõ thiếu dấu): khớp lại trên chuỗi bỏ dấu.
            # Khi truy vấn có dấu, chỉ nhận span tương thích dấu thanh với từ khóa:
            # tránh 'đậm' -> 'đầm' (Dresses), 'vì' -> 'ví' (Wallets), vẫn nhận 'giầy', 'khóac'.
            # Khớp chặt trước; chỉ khi không ra nhãn nào mới cho khớp nới theo ngữ cảnh ('vì da' -> 'ví da'),
            # để 'áo chống nắng vì da' vẫn là áo.
            has_dia = _has_diacritics(q_low)
            # Câu đã có từ sản phẩm khớp chặt ('áo', 'quần', 'giày'...) thì không nới.
            relax_ok = has_dia and match_query_taxonomy(q_low, allow_context=False)["group"] is None
            for allow_context in ((False, True) if relax_ok else (False,)):
                for pat, label, kw_norm, _ in self.article_unacc:
                    for m in pat.finditer(masked):
                        if has_dia and not self._span_matches_kw(q_low[m.start():m.end()], label, kw_norm,
                                                                 allow_context=allow_context):
                            continue
                        if label not in res["articleType"]:
                            res["articleType"].append(label)
                        masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
                if res["articleType"]:
                    break
        if not res["baseColour"]:
            res["baseColour"] = self._standalone_colour(q_low, res)
        if res["baseColour"] and "Blue" not in res["baseColour"]:
            self._add_paired_xanh(q_low, res)
        if not res["baseColour"]:
            # 'màu xanh' không có danh từ sản phẩm phía trước ('nhưng màu xanh', 'cho nữ màu xanh'):
            # chữ 'màu' đã đủ cho biết 'xanh' là màu (cùng quy ước 'xanh' đứng riêng = Blue như trên).
            q_strip = strip_keep_len(q_low)
            for m in _MAU_XANH_RE.finditer(q_strip):
                if not _has_diacritics(q_low) or span_compatible(q_low[m.start():m.end()], "màu xanh"):
                    res["baseColour"] = ["Blue"]
                    break
        if self.fuzzy:
            # Không để khớp mờ đọc "xanh dam" thành "vay dam" (Dresses) hay "tat ca" thành loại khác
            q_norm = _TAT_CA_RE.sub(" ", _DARK_BLUE_RE.sub(" ", res["normalized_query"]))
            if not res["articleType"]:
                # Che chữ màu/giới tính trước khi khớp mờ loại: 'ao xanh' cách 'ao canh' (áo cánh = Tops)
                # đúng 1 ký tự nhưng 'xanh' là màu, không phải lỗi gõ.
                q_art = q_norm
                for pat, *_ in self.colour_unacc + self.gender_unacc:
                    q_art = pat.sub(lambda m: " " * (m.end() - m.start()), q_art)
                q_art = _XANH_RE.sub("    ", q_art)
                # Từ chức năng thông dụng không phải lỗi gõ: 'áo không' cách 'áo phông' 1 ký tự nhưng không phải áo thun
                q_art = _FUZZY_STOPWORDS_RE.sub(lambda m: " " * (m.end() - m.start()), q_art)
                res["articleType"] = self._fuzzy_match_phrases(q_art, self._fuzzy_article_kws)
            if not res["baseColour"]:
                res["baseColour"] = self._fuzzy_match_phrases(q_norm, self._fuzzy_colour_kws)
        return res
