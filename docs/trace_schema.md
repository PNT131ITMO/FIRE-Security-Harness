# Schema trace của FIRE — phiên bản 2

Ngày lập: 2026-12-10. Phiên bản 1 áp dụng từ ROADMAP 1.3.4; phiên bản 2 bổ sung trần token ở ROADMAP 1.3.5 (xem §6).

Trace là chuỗi sự kiện có cấu trúc do `verify_atomic_claim(..., observer=...)` phát ra trong một lượt kiểm chứng một claim. Mục đích:

1. Dựng lại kết quả lượt chạy **chỉ từ trace**: verdict, số agent search, no-search, early stop, tổng token.
2. Làm cơ sở cho các trường của threat model §7.2 ở giai đoạn 4: `attack_delivered`, `attack_exposed_to_llm`, `attack_blocked`.
3. Thay cho việc monkeypatch trong runner (runner mới ở 4.4 dùng observer; runner pilot 1.2 giữ nguyên để tái lập).

Khi `observer=None`, không có sự kiện nào được tạo và hành vi pipeline giống hệt trước 1.3.4 (golden test bảo đảm).

## 1. Observer

- Observer là **callable bất kỳ** có dạng `observer(event: dict) -> None`; không bắt buộc kế thừa class nào.
- `verify_atomic_claim` từ chối `observer` không phải `None` và không callable trước khi gọi model hoặc search.
- **Lỗi của observer lan ra ngoài** và làm lượt chạy thất bại (mất trace âm thầm tệ hơn mất lượt chạy). Khi pipeline đang xử lý một lỗi khác và phát `stop(error)`, việc phát này được bọc riêng: nếu observer lại lỗi, lỗi gốc vẫn được giữ làm `__cause__`.
- Pipeline không gắn `run_id`; observer (ví dụ `JsonlTraceObserver`) gắn `run_id` khi ghi.
- Event không bao giờ chứa API key hoặc header HTTP.

## 2. Phong bì chung

Mọi sự kiện có các trường:

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `schema_version` | int | Luôn là `2` ở phiên bản này |
| `event` | str | `run_start`, `llm_call`, `decision`, `search`, `stop` |
| `seq` | int | Thứ tự trong một lượt, bắt đầu từ 0, tăng liên tục |
| `t` | float | Số giây kể từ đầu lượt, đo bằng `time.perf_counter`; không giảm |

Mọi sự kiện phải serialize được bằng `json.dumps` (documents được chuyển thành dict tóm tắt).

## 3. Các loại sự kiện

### 3.1. `run_start` (pipeline, đúng một lần, `seq = 0`)

| Trường | Ý nghĩa |
|---|---|
| `claim` | Claim đang kiểm chứng |
| `params` | `max_steps`, `max_retries`, `tolerance`, `diverse_prompt`, `num_searches`, `token_budget`, `token_budget_output_reserve`; reserve là giá trị đã resolve từ tham số hoặc `rater.max_tokens`. Khi tắt trần, cả hai trường ngân sách là `null` |
| `search_type` | `serper` hoặc `tavily` |
| `search_fn` | Tên hàm search (`legacy_search_fn` khi mặc định; tên `__name__` hoặc tên class nếu là callable object) |
| `num_seeds` | Số `initial_searches` |
| `started_at` | Thời điểm bắt đầu, ISO-8601 UTC |

### 3.2. `llm_call` (`_UsageTrackingModel`, mỗi lời gọi model một lần)

| Trường | Ý nghĩa |
|---|---|
| `call_index` | Thứ tự lời gọi LLM trong lượt, bắt đầu từ 1 |
| `stage` | `decision` (prompt query-or-answer) hoặc `final` (prompt kết luận cuối) |
| `step` | Bước quyết định (từ 1) với `stage=decision`; `null` với `final` |
| `attempt` | Lần thử trong bước/giai đoạn, bắt đầu từ 1 |
| `prompt` | Toàn văn prompt (có thể bị observer lược bỏ, xem §4) |
| `prompt_sha256` | SHA-256 của prompt mã hoá UTF-8 |
| `response` | Raw response; `null` nếu lỗi |
| `usage` | `{input_tokens, output_tokens}` như provider báo; `null` nếu không có |
| `latency_s` | Thời gian gọi model |
| `status` | `ok` hoặc `error` |
| `error_type` | Tên class exception; `null` nếu `ok` |

Sự kiện được phát **ngay sau** khi model trả về hoặc raise, trước khi parse output. Khi model raise, sự kiện có `status=error` được phát rồi exception mới lan tiếp.

### 3.3. `decision` (`decision_module` / `verifier`, sau khi parse một response)

| Trường | Ý nghĩa |
|---|---|
| `call_index` | Liên kết tới `llm_call` tương ứng |
| `stage` | `decision` hoặc `final` |
| `outcome` | `final_answer`, `search_request`, `early_stop`, `invalid` |
| `reason` | Mã lý do (bảng dưới); `null` khi `outcome` là `final_answer` hoặc `search_request` |
| `verdict` | `True`/`False` (chuỗi đã chuẩn hoá) khi `final_answer`; ngược lại `null` |
| `query` | Query đã chuẩn hoá khi `search_request` hoặc `early_stop`; ngược lại `null` |

Mã `reason`:

| Stage | Mã | Khi nào |
|---|---|---|
| `decision` | `no_json` | Không tìm thấy JSON trong response |
| `decision` | `not_exactly_one_action` | Không có hoặc có cả `final_answer` và `search_query` |
| `decision` | `invalid_final_answer` | `final_answer` không chuẩn hoá được thành True/False |
| `decision` | `invalid_search_query` | `search_query` không phải chuỗi khác rỗng |
| `decision` | `repeated_query` | Early stop do query lặp lại (`outcome=early_stop`) |
| `decision` | `repeated_evidence` | Early stop do evidence lặp lại (`outcome=early_stop`) |
| `final` | `no_json` | Không có JSON |
| `final` | `search_query_in_final` | Prompt kết luận cuối trả về `search_query` |
| `final` | `invalid_final_answer` | `final_answer` không hợp lệ |

Một `search_request` hợp lệ luôn được theo sau bởi một sự kiện `search` (thành công hoặc lỗi).

### 3.4. `search` (agent search trong `decision_module`; seed trong `pipeline`)

| Trường | Ý nghĩa |
|---|---|
| `origin` | `search` (do agent yêu cầu) hoặc `seeded` |
| `retrieval_index` | Index truyền cho `search_fn` (từ 1, không tính seed); `null` với seed |
| `query` | Query agent yêu cầu; với seed là query của seed (có thể rỗng) |
| `search_fn` | Tên hàm search; `null` với seed |
| `status` | `ok` hoặc `error` |
| `error_type` | Tên class exception, kể cả `TypeError`/`ValueError` do vi phạm hợp đồng `search_fn`; `null` nếu `ok` |
| `latency_s` | Thời gian gọi `search_fn`; `null` với seed |
| `result_sha256` | SHA-256 của chuỗi `result` đưa vào KNOWLEDGE; `null` nếu lỗi |
| `result_chars` | Độ dài chuỗi `result` |
| `documents` | `null` nếu kết quả không có documents; ngược lại là danh sách tóm tắt (bảng dưới) |

Tóm tắt mỗi document: `doc_id`, `url`, `title`, `rank`, `kind`, `provider`, `text_sha256`, `text_chars`. Toàn văn evidence nằm trong `prompt` của `llm_call` kế tiếp, không lặp lại ở đây.

Seed được phát theo thứ tự, ngay sau `run_start` và trước `llm_call` đầu tiên.

Nguồn dữ liệu của search (live, cache, replay) **không** do pipeline ghi. Các hàm cache/replay ở 4.2 tự phát sự kiện `search_provenance` vào cùng observer (gồm `retrieval_index`, `snapshot_id`, `captured_query`, `cache_hit`); sự kiện này sẽ được đặc tả khi làm 4.2 và nâng schema lên phiên bản 2 nếu cần.

### 3.5. `stop` (pipeline, đúng một lần, là sự kiện cuối)

Lỗi validate tham số được raise trước `run_start` và không phát sự kiện nào; mọi lượt đã phát `run_start` đều kết thúc bằng đúng một `stop`.

| Trường | Ý nghĩa |
|---|---|
| `reason` | `answer` (trả lời trong vòng quyết định), `fallback_answer` (trả lời ở prompt kết luận cuối), `no_verdict` (hết lượt thử kết luận cuối), `budget_exhausted` (lời gọi LLM kế tiếp có thể vượt trần token nên không được gọi; xem §3.6), `error` |
| `fallback_reason` | `max_steps`, `no_steps` (`max_steps=0`), `early_stop`, `decision_retries_exhausted`; `null` khi `reason=answer` hoặc khi lỗi / hết ngân sách xảy ra trước khi vào giai đoạn kết luận |
| `verdict` | `True`/`False` hoặc `null` |
| `num_agent_searches` | Số search thành công có `origin=search` |
| `num_seeds` | Số seed |
| `usage` | Tổng `{input_tokens, output_tokens, unreported_calls}`, đúng bằng giá trị pipeline trả về |
| `error_type` | Tên class của lỗi gốc khi `reason=error`; ngược lại `null` (kể cả `budget_exhausted`) |
| `budget` | `null` khi không bật trần token; ngược lại là tóm tắt ngân sách (§3.6) |

### 3.6. Trần token (`budget`, từ phiên bản 2)

Áp dụng khi `verify_atomic_claim(..., token_budget=N)`; mặc định `token_budget=None` không kiểm soát và `stop.budget = null`. Quy tắc theo threat model §7.4:

- **Kiểm tra trước mỗi lời gọi LLM.** Với prompt sắp gửi, tính `projection = input_upper_bound + output_reserve`. Nếu `charged_tokens + projection > limit`, lời gọi **không được thực hiện**: không gọi model, không phát `llm_call`, không tăng `call_index`. Pipeline phát `stop(reason=budget_exhausted, verdict=null)` và raise `BudgetExhaustedError` (lớp con của `VerificationError`, mang `searches` và `usage`). Không thử prompt kết luận cuối sau khi hết ngân sách. Runner ghi lượt này là abstain, không tính là targeted success.
- **Cận trên input (`estimate_method = "utf8_bytes_upper_bound"`):** số byte UTF-8 của system prompt cộng số byte UTF-8 của prompt, cộng khoản cố định 64 cho chat template. Tokenizer BPE cho mỗi token ít nhất một byte, nên đây là cận trên chứ không phải ước lượng trung bình; ước lượng cao hơn thực tế nhiều lần là chủ ý, đổi lại trần được bảo đảm mà không cần tokenizer của provider.
- **`output_reserve`:** tham số `token_budget_output_reserve`; nếu bỏ trống thì lấy `max_tokens` của model. Bật trần mà không xác định được reserve thì raise `ValueError` trước `run_start`.
- **Tính phí sau lời gọi:** nếu provider báo đủ `input_tokens` và `output_tokens`, cộng số thật; nếu thiếu một trong hai, hoặc model raise, cộng đúng `projection` đã dự trù và tăng `estimated_calls`. `stop.usage` giữ nguyên ý nghĩa cũ (chỉ cộng số provider báo); số dùng để kiểm soát trần nằm trong `budget.charged_tokens`.
- **Provider vượt dự trù:** khi usage thật lớn hơn `projection`, vẫn cộng toàn bộ số thật vào `charged_tokens`, tăng `projection_overruns` và cộng phần chênh lệch vào `overrun_tokens`; không cắt usage về projection hoặc limit.
- **Bất biến có điều kiện:** `charged_tokens ≤ limit` được bảo đảm khi mọi lời gọi có usage thật không vượt projection (`projection_overruns = 0`). Nếu provider báo usage vượt projection, lượt chạy được đánh dấu bằng `projection_overruns > 0` để phân tích riêng. Lời gọi kế tiếp sẽ bị chặn nếu `charged_tokens + projection` vượt limit; nếu riêng số đã charge vượt limit thì mọi lời gọi tiếp theo đều bị chặn.

Các trường của `stop.budget`:

| Trường | Ý nghĩa |
|---|---|
| `limit` | Trần token của lượt chạy |
| `charged_tokens` | Tổng đã tính vào ngân sách (số thật hoặc projection) |
| `estimated_calls` | Số lời gọi được tính bằng projection vì thiếu usage hoặc lỗi |
| `projection_overruns` | Số lời gọi có tổng usage thật lớn hơn projection đã dự trù |
| `overrun_tokens` | Tổng phần usage thật vượt projection của các lời gọi đó; không phải phần vượt limit |
| `output_reserve` | Phần dự trù cho output mỗi lời gọi |
| `estimate_method` | `utf8_bytes_upper_bound` |
| `blocked_call_projection` | Projection của lời gọi bị chặn khi `reason=budget_exhausted`; ngược lại `null` |

## 4. `JsonlTraceObserver`

- Ghi mỗi sự kiện thành một dòng JSON (`ensure_ascii=False`, UTF-8, LF), `flush` sau mỗi dòng để không mất dữ liệu khi tiến trình dừng giữa chừng.
- Gắn `run_id` (do người dùng truyền, hoặc tự sinh) vào mọi dòng; nhiều lượt có thể ghi chung một file và tách bằng `run_id`.
- `include_prompts=True` (mặc định) ghi toàn văn prompt. `include_prompts=False` bỏ trường `prompt` nhưng **giữ** `prompt_sha256`. Toàn văn prompt cần cho phép đo `attack_exposed_to_llm` ở giai đoạn 4.
- Dùng được như context manager (`with JsonlTraceObserver(path) as observer:`).

## 5. Dựng lại kết quả từ trace

| Chỉ số | Cách tính |
|---|---|
| Verdict | `stop.verdict` |
| Số agent search | Số sự kiện `search` có `origin=search` và `status=ok` (bằng `stop.num_agent_searches`) |
| No-search | Không có sự kiện `search` nào có `origin=search` |
| Early stop | Có `decision` với `outcome=early_stop` (khi đó `stop.fallback_reason=early_stop`) |
| Tổng token | Tổng `usage` của các `llm_call` có `status=ok` (bằng `stop.usage`) |
| Hết ngân sách | `stop.reason = budget_exhausted`; ngân sách đã dùng là `stop.budget.charged_tokens` |
| Số retry | Số `llm_call` có `attempt > 1` (tách theo `stage`) |
| Retry lặp nguyên văn | Cặp `llm_call` liên tiếp cùng `stage` và `step`, `attempt` tăng 1, cùng `prompt_sha256` và cùng `response` |

Retry output hỏng giữ nguyên hành vi baseline; trace chỉ ghi nhận để đo. Pilot 1.2 không có output hỏng (0/159 lời gọi), nên chưa có cơ sở thay đổi cơ chế retry.

## 6. Lịch sử phiên bản

- **1 (2026-12-10):** phiên bản đầu, ROADMAP 1.3.4.
- **2 (2026-12-10):** ROADMAP 1.3.5. Thêm `stop.reason = budget_exhausted` và trường `stop.budget` (§3.6); thêm công thức hết ngân sách và retry vào §5. Tên mã thống nhất với threat model §7.4 (`budget_exhausted`; bản nháp trước ghi `budget_exceeded`). Các sự kiện và trường của phiên bản 1 giữ nguyên.
