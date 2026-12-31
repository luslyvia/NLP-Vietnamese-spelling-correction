"""Giai đoạn 1: Tiền xử lý, che thực thể và phát hiện lỗi bảo thủ bằng Underthesea."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

# Biểu thức chính quy khớp placeholder ENT_1, ENT_2, ... (tránh lỗi replace ENT_1 đè ENT_10)
ENT_PATTERN = re.compile(r"\bENT_\d+\b")

# Biểu thức chính quy cho các định dạng cứng: số hiệu văn bản, ngày tháng, số thập phân/phân cách
STRICT_ENTITY_PATTERN = re.compile(
    r"\b\d+[/\-]\d+(?:[/\-][A-ZĐa-zđ0-9]+)*\b"
    r"|\b\d+(?:[.,]\d+)+\b"
)


def extract_syllables_from_text(text: str) -> list[str]:
    """Tách các âm tiết dạng từ (chữ cái Unicode, không phải số) đã chuyển chữ thường."""
    return [
        tok
        for tok in re.findall(r"[^\W\d_]+", str(text).lower(), flags=re.UNICODE)
        if tok
    ]


def load_underthesea_vocab() -> set[str]:
    """Cố gắng trích xuất từ điển âm tiết chuẩn trực tiếp từ gói underthesea đã cài.

    Trả về tập rỗng nếu phiên bản underthesea không công khai tệp từ điển cục bộ.
    """
    vocab: set[str] = set()
    try:
        import underthesea

        # Quét các file từ điển .txt/.json nhỏ có sẵn trong thư mục gói underthesea
        pkg_dir = Path(underthesea.__file__).resolve().parent
        for candidate in pkg_dir.rglob("*"):
            if not candidate.is_file():
                continue
            name_low = candidate.name.lower()
            if not any(k in name_low for k in ("dict", "vocab", "word", "syllable")):
                continue
            if candidate.stat().st_size > 20 * 1024 * 1024:
                continue
            if candidate.suffix.lower() not in {".txt", ".dic"}:
                continue
            try:
                with open(candidate, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        word = line.split("\t")[0].split(",")[0].strip()
                        for syl in extract_syllables_from_text(word):
                            vocab.add(syl)
            except OSError:
                continue
    except ImportError:
        logger.warning("Chưa cài đặt gói 'underthesea'. Không thể nạp từ điển mặc định.")
    return vocab


def build_vocabulary(
    extra_texts: Iterable[str] | None = None,
    vocab_file: str | Path | None = None,
) -> tuple[set[str], str]:
    """Xây dựng từ điển âm tiết cho bộ phát hiện lỗi (ưu tiên từ điển Underthesea / file ngoài).

    Ghi chú: Tránh chỉ dùng train_df['clean_text'] làm nguồn duy nhất để giảm rò rỉ dữ liệu
    khi đánh giá Over-Correction trên tập Train và giảm gắn cờ nhầm trên tập Test.
    """
    vocab: set[str] = set()
    sources: list[str] = []

    if vocab_file and Path(vocab_file).exists():
        vocab_path = Path(vocab_file)
        if vocab_path.suffix.lower() == ".json":
            with open(vocab_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            vocab.update(str(w).lower() for w in data)
        else:
            with open(vocab_path, "r", encoding="utf-8") as f:
                for line in f:
                    for syl in extract_syllables_from_text(line):
                        vocab.add(syl)
        sources.append(f"file:{vocab_path.name}")

    uts_vocab = load_underthesea_vocab()
    if uts_vocab:
        vocab.update(uts_vocab)
        sources.append(f"underthesea({len(uts_vocab)})")

    if extra_texts is not None:
        before = len(vocab)
        for text in extra_texts:
            vocab.update(extract_syllables_from_text(text))
        added = len(vocab) - before
        sources.append(f"corpus(+{added})")

    if not uts_vocab and not vocab_file:
        logger.warning(
            "Không tìm thấy từ điển từ underthesea hoặc file từ điển ngoài; "
            "đang dùng tạm tập âm tiết từ corpus. Nên cung cấp file từ điển tiếng Việt "
            "đầy đủ để giảm OFR trên tập Test và tránh rò rỉ trên tập Train."
        )

    return vocab, ", ".join(sources) if sources else "empty"


def save_vocabulary(vocab: set[str], path: str | Path) -> None:
    """Lưu từ điển âm tiết ra file JSON để dùng lại thống nhất khi đánh giá local."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sorted(vocab), f, ensure_ascii=False)


def load_saved_vocabulary(path: str | Path) -> set[str]:
    """Đọc từ điển âm tiết đã lưu cùng checkpoint mô hình."""
    with open(path, "r", encoding="utf-8") as f:
        return set(json.load(f))


def norm_tokens(text: str) -> list[str]:
    """Tách token chuẩn hóa phục vụ đánh giá và căn chỉnh vị trí (Mục 4.2)."""
    text = unicodedata.normalize("NFC", str(text)).lower().strip()
    text = re.sub(r"([.,!?;:()\[\]\"'—–-])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()


def is_word_token(tok: str) -> bool:
    """Kiểm tra token có phải là từ/âm tiết hợp lệ để chấm điểm (bỏ dấu câu và số)."""
    if ENT_PATTERN.fullmatch(tok.upper()):
        return False
    return bool(re.match(r"^\w+$", tok, flags=re.UNICODE)) and not tok.isdigit()


class UndertheseaStage1:
    """Thực thi Giai đoạn 1: chuẩn hóa, tách câu, che thực thể và phát hiện lỗi bảo thủ."""

    def __init__(self, vocab: set[str]) -> None:
        self.vocab = {w.lower() for w in vocab}
        self.strict_pattern = STRICT_ENTITY_PATTERN
        self._ner_fn = None
        self._sent_tok_fn = None
        self._tried_import = False

    def _ensure_underthesea(self) -> None:
        """Import lười underthesea để script vẫn chạy được phần chuẩn hóa khi thiếu gói."""
        if self._tried_import:
            return
        self._tried_import = True
        try:
            from underthesea import ner, sent_tokenize

            self._ner_fn = ner
            self._sent_tok_fn = sent_tokenize
        except ImportError:
            logger.warning("Không tìm thấy 'underthesea'. Chỉ sử dụng regex cho Stage 1.")

    def normalize_text(self, text: str) -> str:
        """Chuẩn hóa Unicode NFC, xóa ký tự ẩn/điều khiển và chuẩn hóa dấu câu/khoảng trắng."""
        text = unicodedata.normalize("NFC", str(text))
        # Xóa ký tự điều khiển và ký tự ẩn (zero-width space, BOM...)
        text = re.sub(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\ufeff]", "", text)
        # Xóa khoảng trắng thừa trước dấu câu và thêm khoảng trắng sau dấu câu nếu dính chữ
        text = re.sub(r"\s+([.,!?;:)\]\"'])", r"\1", text)
        text = re.sub(r"([(\[\"])\s+", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def segment_sentences(self, text: str) -> list[str]:
        """Tách văn bản dài thành các câu chuẩn bằng Underthesea (Mục 3.2)."""
        normed = self.normalize_text(text)
        if not normed:
            return []
        self._ensure_underthesea()
        if self._sent_tok_fn is None:
            return [normed]
        try:
            sents = [s.strip() for s in self._sent_tok_fn(normed) if s.strip()]
            return sents if sents else [normed]
        except Exception as exc:
            logger.warning("Lỗi sent_tokenize (%s), giữ nguyên câu gốc.", exc)
            return [normed]

    def mask_entities(
        self,
        text: str,
        use_ner: bool = True,
    ) -> tuple[str, dict[str, str]]:
        """Tính năng cốt lõi: che thực thể cứng (regex) và thực thể tên (NER) bằng ENT_i."""
        entity_map: dict[str, str] = {}
        idx = 1

        def _repl_regex(match: re.Match[str]) -> str:
            nonlocal idx
            key = f"ENT_{idx}"
            entity_map[key] = match.group(0)
            idx += 1
            return key

        # Bước 1: Che số hiệu văn bản, ngày tháng, số thập phân
        masked_text = self.strict_pattern.sub(_repl_regex, text)

        if not use_ner:
            return masked_text, entity_map

        # Bước 2: Che thực thể định danh bằng Underthesea NER
        self._ensure_underthesea()
        if self._ner_fn is None:
            return masked_text, entity_map

        try:
            ner_tags = self._ner_fn(masked_text)
            tokens_out: list[str] = []
            current_ent: list[str] = []
            for item in ner_tags:
                word, label = item[0], item[3]
                is_existing_placeholder = bool(ENT_PATTERN.fullmatch(word))
                if label != "O" and not is_existing_placeholder:
                    current_ent.append(word)
                else:
                    if current_ent:
                        key = f"ENT_{idx}"
                        entity_map[key] = " ".join(current_ent)
                        tokens_out.append(key)
                        idx += 1
                        current_ent = []
                    tokens_out.append(word)
            if current_ent:
                key = f"ENT_{idx}"
                entity_map[key] = " ".join(current_ent)
                tokens_out.append(key)
            masked_text = " ".join(tokens_out)
        except Exception as exc:
            logger.warning("Lỗi Underthesea NER (%s); chỉ giữ kết quả che bằng regex.", exc)

        return self.normalize_text(masked_text), entity_map

    def restore_entities(self, text: str, entity_map: dict[str, str]) -> str:
        """Khôi phục an toàn các placeholder ENT_i bằng 1 lượt regex (tránh lỗi ENT_1 đè ENT_10)."""
        if not entity_map:
            return text
        return ENT_PATTERN.sub(lambda m: entity_map.get(m.group(0), m.group(0)), text)

    def detect_potential_errors(
        self,
        masked_text: str,
        use_pos_ner: bool = True,
    ) -> tuple[list[str], list[int]]:
        """Tính năng cốt lõi: phát hiện bảo thủ token nghi ngờ lỗi.

        Chỉ xét token mang nhãn NER == 'O' (không phải thực thể) và không phải ENT_i,
        dấu câu hay chữ số, sau đó đối chiếu với từ điển self.vocab (Mục 3.4).
        """
        self._ensure_underthesea()
        tokens: list[str] = []
        non_entity_mask: list[bool] = []

        if use_pos_ner and self._ner_fn is not None:
            try:
                ner_tags = self._ner_fn(masked_text)
                for item in ner_tags:
                    word, label = str(item[0]), str(item[3])
                    tokens.append(word)
                    non_entity_mask.append(label == "O" and not ENT_PATTERN.fullmatch(word))
            except Exception as exc:
                logger.warning("Lỗi NER khi phát hiện lỗi (%s); fallback sang split().", exc)
                tokens = masked_text.split()
                non_entity_mask = [not ENT_PATTERN.fullmatch(t) for t in tokens]
        else:
            tokens = masked_text.split()
            non_entity_mask = [not ENT_PATTERN.fullmatch(t) for t in tokens]

        flagged_indices: list[int] = []
        for i, (tok, check_me) in enumerate(zip(tokens, non_entity_mask)):
            if not check_me:
                continue
            # Tách các âm tiết con nếu NER gộp từ ghép (VD: "nghiên cứu" hoặc "mê trín")
            sub_parts = re.findall(r"[^\W_]+", tok.lower(), flags=re.UNICODE)
            if not sub_parts:
                continue
            for part in sub_parts:
                if part.isdigit():
                    continue
                if part not in self.vocab:
                    flagged_indices.append(i)
                    break

        return tokens, flagged_indices