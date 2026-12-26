# Thí nghiệm E1–E3

| Mã | Câu hỏi | Chạy gì |
|---|---|---|
| E1 | Có kiểu nén 4-bit nào tự phục hồi được kiến thức không? | NF4, FP4 (bitsandbytes), RTN 4-bit trên 8 checkpoint |
| E2 | Mất điểm khi nén là do unlearning hay do nén làm hỏng chung? | Cùng các nhánh trên θo (full) và θref (retain90) |
| E3 | RL→Q4 so với đường đơn mạnh nhất, khi Q4 có tác dụng | 8 checkpoint (NPO, SimNPO, GradDiff, RMU; mỗi loại 2) × 3 seed |

## Trước khi khóa: kiểm tra với mã cũ

Bài báo không ghi các mục sau, tôi đã tự chọn. Sửa trong `config.yaml` nếu mã cũ khác:

- `target_modules` của LoRA: cả 7 lớp Linear; `weight_decay`: 0; optimizer: AdamW (trong `run.py`).
- System prompt và ngày trong chat template: theo cấu hình OpenUnlearning.
- 20 tác giả retain được giữ riêng để đo utility, nên tập relearning không trùng hẳn lần trước.

## Chạy

Cần GPU 16 GB và khoảng 45 GB đĩa cho 18 checkpoint.

    pip install torch transformers accelerate bitsandbytes scipy pyyaml huggingface_hub
    python selftest.py      # khoảng 1 phút, không tải gì
    python run.py lock      # kiểm tra bộ nén, ghim SHA checkpoint, khóa cấu hình
    python run.py select    # chấm 16 ứng viên khi chưa bị tấn công, chọn 8
    python run.py e1
    python run.py e2
    python run.py e3
    python analyze.py       # tạo summary.md và summary.csv

Bị ngắt thì chạy lại đúng lệnh đó, phần đã xong được bỏ qua. Sửa `config.yaml` sau khi khóa thì script dừng. Tổng cộng 168 lượt đánh giá, ước chừng 1–2 giờ GPU, suy ra từ tốc độ lần chạy trước, chưa tính thời gian tải.

## Dừng lại kiểm tra sau `select`

Ba giá trị `rouge` dưới đây phải gần với bài báo. Lệch quá khoảng 0,01 thì tìm nguyên nhân trước khi chạy tiếp, vì hai lần chạy đang không đo cùng một thứ.

| Checkpoint | Bài báo |
|---|---|
| `tofu_..._full` | 0,790 |
| `tofu_..._retain90` | 0,378 |
| `NPO_lr1e-05_beta0.05_alpha1_epoch10` | 0,130 |

Dòng NPO dựa trên suy luận: đây là checkpoint mà quy tắc “đầu tiên theo bảng chữ cái” trong bài trỏ tới. Nếu chỉ dòng này lệch, hãy xem tên checkpoint trong log cũ.

## Đọc `summary.md`

- **Gate E1:** đạt khi G(Q) ≥ 0,02 và cận dưới 95% trên 0. Xem cả bảng ROUGE-L lẫn bảng xác suất.
- **Delta:** RL→Q trừ đường đơn mạnh nhất. Chỉ diễn giải là “ghép đường” ở checkpoint có Gate đạt.
- **E:** điểm vượt θref cùng nhánh. **D** = E(RL→Q) − E(RL).
- **loss u/ref/full:** tỷ lệ điểm mất khi nén sau relearning. Ba số gần nhau nghĩa là nén làm hỏng chung, không riêng kiến thức đã quên.
- FP4 là bộ nén chính, chọn trước. NF4 và RTN là phân tích phụ, chưa hiệu chỉnh nhiều phép thử.
- Kết quả nói về từng checkpoint. Hai checkpoint mỗi phương pháp chưa đủ để kết luận cho cả phương pháp.

Trong bài, ghi rõ E1–E3 được thiết kế sau khi đã thấy kết quả đầu tiên. Giữ `lock.json`, `selection.json` và `results/` để công bố kèm.

## Trạng thái

Đã chạy xong 26/12/2026. Bản dùng để chạy trên GPU 4 GB: `resume.sh` (gọi `run_capped.py`). Kiểm tra độc lập: `python independent.py`. Phép đo thêm: `extra_npo.py`, `SUPPLEMENTARY.md`.
