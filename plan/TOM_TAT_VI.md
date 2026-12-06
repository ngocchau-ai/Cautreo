# Tóm tắt kế hoạch (tiếng Việt)

Thư mục `plan/` là bộ kế hoạch thực thi cho Claude Code. Điểm vào: `plan/00_START_HERE.md`.

- **Mục tiêu theo thứ tự ưu tiên:** (A) độ chính xác của bản nén sâu cải thiện và tiếp tục cải thiện; (B) tốc độ chạm trần thiết bị; (C) chạy task nhiều triệu token không tràn; (D) desktop app có UI; (E) sau model ≤8B thì nén sâu model cỡ 3xB của ít nhất 2 họ.
- **Lịch:** tuần 1 (đến 13/12) làm engine, nén 3,5-bit, vòng học 1, bộ nhớ v0 trên model ≤8B. Tuần 2 (đến 20/12) làm model 3xB, vòng học 2–3, desktop app, bài thử 5 triệu token.
- **Cách chạy:** 12 luồng việc, hàng đợi ở `docs/tasks/`, mỗi việc kết thúc ở DONE hoặc BLOCKED rồi sang việc kế; chỉ dừng hỏi anh trong 3 trường hợp ghi ở file 00.
- **Cổng nghiệm thu:** file 01. Mọi con số phải có file JSON và lệnh chạy lại được (file 08).
- **Rủi ro và cách xử lý:** file 07.
- **Báo cáo:** `plan/reports/PROGRESS.md` (từng việc), `NEEDS_OWNER.md` (việc cần anh), `FINAL.md` (tổng kết).
- **Không dùng API model của hãng** (Alibaba/Qwen hay hãng khác) để dựng Cautreo; chỉ dùng Claude Code, Antigravity và sub-agent (quyết định của anh Vĩ 06/12 16:12).
