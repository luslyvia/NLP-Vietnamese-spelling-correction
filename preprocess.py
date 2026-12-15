import re
import unicodedata

# 5 dấu thanh dạng ký tự tổ hợp của Unicode (sắc, huyền, hỏi, ngã, nặng)
TONE_MARKS = {"\u0301", "\u0300", "\u0309", "\u0303", "\u0323"}
VOWELS = "aăâeêioôơuưy"
PUNCT = r"[.,;:!?…()\[\]{}\"“”‘’«»]"


def remove_noise(text):
    """Bước 1: Đổi xuống dòng/tab thành dấu cách và xóa emoji, ký tự điều khiển."""
    chars = []
    for ch in text:
        if ch in "\n\r\t":
            chars.append(" ")
        elif unicodedata.category(ch) not in ("So", "Cc", "Cf", "Co", "Cs"):
            chars.append(ch)
    return "".join(chars)


def normalize_tone(word):
    """Bước 3: Đưa dấu thanh của 1 âm tiết về đúng vị trí truyền thống (VD: cuả -> của, hoà -> hòa)."""
    if not word.isalpha():
        return word

    # Tách riêng dấu thanh ra khỏi chữ cái gốc
    nfd = unicodedata.normalize("NFD", word)
    tones = [c for c in nfd if c in TONE_MARKS]
    if len(tones) != 1:  # Không có dấu thanh hoặc có >= 2 dấu -> giữ nguyên
        return word

    tone = tones[0]
    clean_word = unicodedata.normalize("NFC", "".join(c for c in nfd if c not in TONE_MARKS))
    low = clean_word.lower()

    # Tìm vị trí các nguyên âm trong âm tiết
    vowel_idx = [i for i, ch in enumerate(low) if ch in VOWELS]
    if low.startswith("qu") and 1 in vowel_idx:
        vowel_idx.remove(1)
    elif low.startswith("gi") and len(vowel_idx) > 1 and 1 in vowel_idx:
        vowel_idx.remove(1)

    # Nếu không có nguyên âm hoặc nguyên âm không đứng liền nhau (từ nước ngoài) -> giữ nguyên
    if not vowel_idx or vowel_idx != list(range(vowel_idx[0], vowel_idx[-1] + 1)):
        return word

    # Chọn vị trí đặt dấu thanh theo 4 quy tắc tiếng Việt:
    special = [i for i in vowel_idx if low[i] in "ăâêôơư"]
    if special:                                     # 1. Ưu tiên nguyên âm có mũ/móc (trường, quốc)
        pos = special[-1]
    elif len(vowel_idx) in (1, 3):                  # 2. 1 nguyên âm (bàn) hoặc 3 nguyên âm (ngoài -> giữa)
        pos = vowel_idx[len(vowel_idx) // 2]
    elif vowel_idx[-1] < len(low) - 1:              # 3. 2 nguyên âm + có phụ âm cuối (toán, hoàng)
        pos = vowel_idx[1]
    else:                                           # 4. 2 nguyên âm + không phụ âm cuối (hòa, của, thủy)
        pos = vowel_idx[0]

    chars = list(clean_word)
    chars[pos] = unicodedata.normalize("NFC", chars[pos] + tone)
    return "".join(chars)


def normalize_text(text, lowercase=True):
    """Hàm tiền xử lý tổng hợp (dùng chung cho cả câu sai và câu đúng)."""
    text = unicodedata.normalize("NFC", text)
    text = remove_noise(text)                                                # Bước 1: Bỏ nhiễu
    if lowercase:
        text = text.lower()                                                  # Bước 2: Chữ thường
    text = re.sub(rf"(?<!\d){PUNCT}|{PUNCT}(?!\d)", r" \g<0> ", text)       # Tách dấu câu, giữ số 3.5
    words = [normalize_tone(w) for w in text.split()]                        # Bước 3: Chuẩn hóa dấu thanh
    return " ".join(words)
