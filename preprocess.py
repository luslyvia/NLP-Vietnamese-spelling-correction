"""
Tiền xử lý văn bản tiếng Việt theo các bước của bài VSEC (mục 3.3).

    Bước 1 - Loại ký tự nhiễu (emoji, ký tự điều khiển, xuống dòng)
    Bước 2 - Chuyển chữ hoa thành chữ thường
    Bước 3 - Chuẩn hóa dấu thanh (ví dụ "cuả" -> "của", "hoà" -> "hòa")
    (+) Chuẩn hóa Unicode NFC và tách dấu câu khỏi chữ, để mỗi âm tiết là một token
        cách nhau bởi khoảng trắng -> thuận tiện cho tokenizer và cho việc căn chỉnh khi đánh giá.

Bước 4-5 của VSEC (tách âm tiết bị dính, gộp âm tiết bị tách rời) cần từ điển âm tiết
và chính là một dạng "sửa lỗi", nên chưa làm ở đây. Bộ VSEC trên Hugging Face đã
được xử lý các bước này sẵn.

QUAN TRỌNG: luôn áp dụng CÙNG một hàm normalize_text() cho cả câu sai (src) và câu đúng (tgt).
"""
import re
import unicodedata

# 5 dấu thanh ở dạng ký tự tổ hợp (combining) của Unicode
TONE_MARKS = {
    "\u0301",  # sắc
    "\u0300",  # huyền
    "\u0309",  # hỏi
    "\u0303",  # ngã
    "\u0323",  # nặng
}
VOWELS = set("aăâeêioôơuưy")
VOWELS_WITH_DIACRITIC = set("ăâêôơư")

PUNCT = r"[.,;:!?…()\[\]{}\"“”‘’«»]"


def _split_tone(ch):
    """Tách 1 ký tự thành (ký tự không dấu thanh, dấu thanh hoặc None). Ví dụ 'ộ' -> ('ô', nặng)."""
    decomposed = unicodedata.normalize("NFD", ch)
    tones = [c for c in decomposed if c in TONE_MARKS]
    base = "".join(c for c in decomposed if c not in TONE_MARKS)
    return unicodedata.normalize("NFC", base), (tones[0] if tones else None)


def _add_tone(ch, tone):
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", ch) + tone)


def normalize_tone_word(word):
    """
    Đặt lại dấu thanh của 1 âm tiết về đúng vị trí theo kiểu truyền thống:
    hòa, thủy, khỏe, của, hoàng, trường, quốc, giữa ...
    Âm tiết không giống tiếng Việt (2 dấu thanh, nguyên âm không liền nhau...) được giữ nguyên.
    """
    if not word.isalpha():
        return word

    bases, tone = [], None
    for ch in word:
        base, t = _split_tone(ch)
        if t is not None:
            if tone is not None:      # có 2 dấu thanh -> không phải âm tiết hợp lệ
                return word
            tone = t
        bases.append(base)
    if tone is None:
        return word

    lower = "".join(bases).lower()
    idx = [i for i, c in enumerate(lower) if c in VOWELS]

    # "qu" và "gi" ở đầu âm tiết: u / i là một phần của phụ âm đầu
    if lower.startswith("qu"):
        idx = [i for i in idx if i != 1]
    elif lower.startswith("gi") and any(i > 1 for i in idx):
        idx = [i for i in idx if i != 1]

    if not idx or idx != list(range(idx[0], idx[-1] + 1)):
        return word

    has_final_consonant = idx[-1] < len(lower) - 1
    marked = [i for i in idx if lower[i] in VOWELS_WITH_DIACRITIC]

    if marked:                    # ưa, ươ, iê, uô ... -> nguyên âm có mũ/móc (lấy cái sau cùng)
        pos = marked[-1]
    elif len(idx) == 1:
        pos = idx[0]
    elif len(idx) == 3:           # oai, oay, uyu -> nguyên âm giữa
        pos = idx[1]
    elif has_final_consonant:     # hoàng, toán, huỳnh -> nguyên âm thứ hai
        pos = idx[1]
    else:                         # hòa, thủy, của, mía -> nguyên âm thứ nhất
        pos = idx[0]

    bases[pos] = _add_tone(bases[pos], tone)
    return "".join(bases)


def remove_noise(text):
    """Bước 1: bỏ emoji/ký hiệu đặc biệt và ký tự điều khiển; xuống dòng, tab -> khoảng trắng."""
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ch in "\n\r\t":
            out.append(" ")
        elif cat in ("So", "Cc", "Cf", "Co", "Cs"):
            continue
        else:
            out.append(ch)
    return "".join(out)


def space_punctuation(text):
    """Tách dấu câu khỏi chữ ('đẹp.' -> 'đẹp .'), nhưng giữ nguyên số như 3.5 hay 1,000."""
    return re.sub(rf"(?<!\d){PUNCT}|{PUNCT}(?!\d)", lambda m: f" {m.group(0)} ", text)


def normalize_text(text, lowercase=True):
    text = unicodedata.normalize("NFC", text)
    text = remove_noise(text)                                  # Bước 1
    if lowercase:
        text = text.lower()                                    # Bước 2
    text = space_punctuation(text)
    words = [normalize_tone_word(w) for w in text.split()]     # Bước 3
    return " ".join(words)


if __name__ == "__main__":
    tests = [
        "Hoà bình, KHOẺ mạnh!!! 😀",
        "cuả tôi\tlà thuỷ thủ\n",
        "Năm 2020, giá tăng 3.5% (khoảng 1,000 đồng).",
        "giữa trường quốc gia, huỳnh hoàng, khuỷu tay, ngoài sân",
    ]
    for t in tests:
        print(repr(t), "->", repr(normalize_text(t)))
