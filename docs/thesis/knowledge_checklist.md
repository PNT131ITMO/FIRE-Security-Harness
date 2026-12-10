# Checklist tự học

Đánh dấu `[x]` khi bạn tự giải thích được mục đó mà không cần nhìn tài liệu. ★ là mục hội đồng dễ hỏi.

---

## Phần 1. Kiến thức nền tảng về LLM

### 1.1. Mô hình ngôn ngữ
- [ ] ★ LLM là gì: mô hình dự đoán token tiếp theo
- [ ] Kiến trúc Transformer ở mức khái niệm: self-attention, decoder-only
- [ ] Pre-training, instruction tuning, RLHF
- [ ] ★ Hallucination: vì sao LLM "bịa" và vì sao cần bằng chứng bên ngoài
- [ ] Kiến thức tham số (parametric knowledge) và giới hạn theo thời điểm huấn luyện (knowledge cutoff)

### 1.2. Token và cửa sổ ngữ cảnh
- [ ] ★ Token là gì; tokenization BPE và byte-level BPE
- [ ] Quan hệ giữa số ký tự, số byte UTF-8 và số token
- [ ] Cửa sổ ngữ cảnh (context window) và giới hạn độ dài đầu vào
- [ ] Input tokens, output tokens và cách tính chi phí API

### 1.3. Sinh văn bản
- [ ] ★ Temperature, top-p, greedy decoding
- [ ] `max_tokens` và hiện tượng output bị cắt cụt
- [ ] ★ Vì sao temperature 0 vẫn không bảo đảm kết quả tất định
- [ ] Non-determinism của LLM khi gọi qua API và qua nhà cung cấp trung gian

### 1.4. Prompting
- [ ] System prompt, user prompt, định dạng chat
- [ ] Zero-shot, few-shot, in-context learning
- [ ] ★ Chain-of-thought (yêu cầu suy luận từng bước)
- [ ] Ép định dạng đầu ra (JSON) và xử lý khi model trả về sai định dạng
- [ ] Prompt template và placeholder

### 1.5. Embedding và độ tương đồng
- [ ] Embedding câu là gì
- [ ] ★ Cosine similarity và cách dùng ngưỡng
- [ ] Sentence-BERT; model `all-MiniLM-L6-v2`

### 1.6. RAG
- [ ] ★ Retrieval-Augmented Generation: retriever + generator
- [ ] Nguồn truy xuất: vector database, search engine
- [ ] ★ RAG một bước và RAG lặp (iterative)
- [ ] Ưu điểm và rủi ro của việc đưa tài liệu bên ngoài vào prompt

### 1.7. LLM agent
- [ ] ★ Agent là gì: vòng lặp suy nghĩ → hành động → quan sát
- [ ] Tool use (gọi công cụ)
- [ ] ReAct ở mức khái niệm
- [ ] Điều kiện dừng của agent và chi phí của vòng lặp

### 1.8. Bảo mật LLM (nền tảng)
- [ ] ★ Vì sao LLM không tách được "chỉ thị" và "dữ liệu" trong cùng một prompt
- [ ] ★ Prompt injection trực tiếp và gián tiếp
- [ ] Phân biệt prompt injection và jailbreak
- [ ] ★ OWASP Top 10 for LLM, mục LLM01

### 1.9. Kiểm chứng sự thật bằng LLM
- [ ] ★ Bài toán fact-checking: claim, evidence, verdict
- [ ] ★ Bộ dữ liệu FEVER: SUPPORTS / REFUTES / NOT ENOUGH INFO
- [ ] Atomic claim (nhận định nguyên tử)
- [ ] SAFE: kiểm chứng từng atomic claim bằng Google Search
- [ ] ★ FIRE: kiểm chứng bằng vòng lặp tìm kiếm và xác minh

---

## Phần 2. Kiến thức chuyên sâu của Giai đoạn 1

### 2.1. Thuật toán FIRE
- [ ] ★ Luồng hoạt động: claim → KNOWLEDGE → LLM quyết định → search → cập nhật KNOWLEDGE → lặp lại
- [ ] ★ Prompt `query_or_answer`: trả về `final_answer` hoặc `search_query` dạng JSON
- [ ] ★ Prompt `final_answer`: buộc chọn True hoặc False
- [ ] KNOWLEDGE được ghép từ các kết quả search; bằng `N/A` khi chưa search lần nào
- [ ] ★ Ý nghĩa các tham số: `max_steps` = 5, `max_retries` = 10, `tolerance` = 2, `num_searches` = 3, `diverse_prompt` = false
- [ ] ★ Early stop do query lặp lại: query mới có cosine > 0,9 so với query trước
- [ ] Early stop do evidence lặp lại: hai kết quả search gần nhất có cosine > 0,9
- [ ] ★ Các lối ra của pipeline: trả lời trực tiếp, early stop, hết retry, hết `max_steps`, lỗi, hết ngân sách token
- [ ] Nhánh fallback: hết bước thì buộc kết luận dựa trên context đã có
- [ ] Vì sao FIRE rẻ hơn SAFE
- [ ] ★ Vì sao FIRE dễ bị tấn công hơn RAG một bước: truy vấn tiếp theo, quyết định dừng, kiến thức tích luỹ

### 2.2. Cấu hình baseline (1.1)
- [ ] ★ Model `agnes-2.5-flash` qua `ChatOpenAI`; `max_tokens` = 2048
- [ ] ★ Tavily: `max_results` = 3, `search_depth` = basic, lấy trường `content`
- [ ] Serper: answerBox, knowledgeGraph, organic
- [ ] ★ Cách ghép kết quả: Tavily nối bằng `\n\n`, Serper nối bằng dấu cách
- [ ] `baseline.yaml` (temperature 0,5) và `fire_eval_v1.yaml` (temperature 0): vai trò của từng file
- [ ] ★ Các điểm khác biệt so với FIRE gốc (commit `cd7cb4a…`): LLM, retrieval, parser, thay placeholder, similarity, xử lý lỗi, usage
- [ ] Vì sao không tuyên bố tái lập con số của bài báo FIRE
- [ ] Hash prompt, `pip freeze`, commit thực thi: dùng để làm gì

### 2.3. Đo tính tất định (1.2)
- [ ] ★ Thiết kế pilot: 20 claim paper_dev (10 True / 10 False), 3 lần lặp, chế độ replay và live
- [ ] Replay query và live search khác nhau thế nào
- [ ] ★ Kết quả: live 18/20 claim có verdict giống nhau qua 3 lần; 0 raw response trùng nguyên văn
- [ ] ★ No-search chiếm 50–65% số lượt; hệ quả với kịch bản search-time
- [ ] 0/159 output không hợp lệ; vì sao chưa sửa cơ chế retry
- [ ] Accuracy sơ bộ 58/60 phần lớn đến từ kiến thức sẵn có của model
- [ ] ★ Đối chứng sạch–sạch (threat model §7.5): đo mức nhiễu nền
- [ ] ★ Positional replay (§7.6): trả lại kết quả search theo thứ tự lần gọi
- [ ] Thiên lệch về False khi thiếu bằng chứng; ảnh hưởng tới ASR của tấn công `force_false`

### 2.4. Kiểm thử bảo vệ baseline (1.3.1)
- [ ] ★ Golden / characterization test: mục đích và giới hạn
- [ ] Golden pipeline (16 case) và golden retriever (18 case)
- [ ] ★ Mutation testing: đột biến, đột biến bị bắt, đột biến tương đương
- [ ] Vì sao phải ghi golden **trước** khi refactor
- [ ] Hash file nguồn trong golden và vấn đề LF/CRLF

### 2.5. Tài liệu có cấu trúc (1.3.2)
- [ ] ★ `EvidenceDocument`: text, url, title, provider, rank, kind, query, `doc_id`
- [ ] `search_documents` và `render_documents`; vì sao chuỗi đưa cho LLM phải giống từng byte
- [ ] ★ Ý nghĩa của rank: Serper dùng `position`, Tavily dùng thứ tự trong mảng; answerBox/KG không có rank
- [ ] `doc_id` không tính `kind`: hệ quả khi drop tài liệu
- [ ] Vì sao defense cần ranh giới từng tài liệu thay vì một chuỗi gộp

### 2.6. Điểm nối (1.3.3)
- [ ] ★ `initial_searches` (chế độ seeded): seed có trong KNOWLEDGE nhưng không vào lịch sử early stop, không tốn `max_steps`, không làm dịch `retrieval_index`
- [ ] ★ Hợp đồng `search_fn`: trả về `GoogleSearchResult`, `result` là str, `origin = 'search'`, không đổi query
- [ ] `legacy_search_fn` và `structured_search_fn`
- [ ] Vì sao lỗi hợp đồng phải raise thay vì tự sửa ngầm
- [ ] Defense sau này được gắn vào như một `search_fn` bọc bên ngoài

### 2.7. Trace (1.3.4)
- [ ] ★ Các sự kiện: `run_start`, `llm_call`, `decision`, `search`, `stop`
- [ ] Phong bì chung: `schema_version`, `event`, `seq`, `t`
- [ ] Các mã lý do của `decision` và của `stop`
- [ ] ★ Dựng lại từ trace: verdict, số lần search, no-search, early stop, tổng token
- [ ] Observer lỗi thì lượt chạy thất bại; vì sao không được nuốt lỗi
- [ ] `JsonlTraceObserver`, `include_prompts`, không ghi API key
- [ ] Liên hệ trace với `attack_delivered`, `attack_exposed_to_llm`, `attack_blocked`

### 2.8. Trần token (1.3.5)
- [ ] ★ Trần 100.000 token mỗi lượt chạy (threat model §7.4)
- [ ] ★ Kiểm tra **trước** mỗi lời gọi, không phải sau
- [ ] ★ Cận trên đầu vào = byte UTF-8 của (system prompt + prompt) + 64; vì sao là cận trên an toàn
- [ ] `output_reserve` = `max_tokens`
- [ ] Tính phí: dùng usage thật; khi thiếu usage hoặc model lỗi thì tính bằng projection
- [ ] ★ Bất biến `charged_tokens ≤ limit` và trường hợp provider báo vượt (`projection_overruns`)
- [ ] `BudgetExhaustedError`, `stop.reason = budget_exhausted`
- [ ] Schema trace v2: thêm trường `budget`

### 2.9. Smoke test và đóng giai đoạn (1.3.6)
- [ ] ★ Vì sao phải đăng ký trước giao thức và tiêu chí (S1–S7) trước khi chạy
- [ ] Cấu hình A (đường baseline mặc định) và cấu hình B (structured search + trace + budget)
- [ ] Kết quả: 4/4 lượt có verdict và trace hợp lệ; tỷ số cận trên/thực tế 1,95–2,84
- [ ] ★ Nguồn đáng chú ý: `en.wikipedia.org` ở rank 1, `althistory.fandom.com` ở rank 2
- [ ] Smoke test chứng minh được gì và không chứng minh được gì

### 2.10. Tổng kết giai đoạn 1
- [ ] ★ Vẽ lại và giải thích [sơ đồ FIRE baseline](../diagrams/FIRE-baseline.drawio), chỉ ra bề mặt tấn công
- [ ] ★ Chỉ ra vị trí đặt lớp phòng thủ: giữa search và KNOWLEDGE
- [ ] Ba điểm nối còn thiếu: `prompt_variant`, `answer_gate` / `DefenseAbstain`, `defense_decision`
- [ ] Giải thích vì sao mọi thay đổi ở giai đoạn 1 đều không đổi hành vi mặc định

---

## Câu hỏi tự kiểm tra

1. Vì sao temperature 0 không đủ để so sánh hệ thống có và không có defense? Cần làm gì thay thế?
2. Tài liệu web đi qua những bước nào trước khi tới prompt của LLM trong FIRE?
3. Với `tolerance = 2`, khi nào FIRE dừng sớm?
4. Tỷ lệ no-search cao ảnh hưởng thế nào tới thí nghiệm search-time?
5. Golden test chứng minh được điều gì, và không chứng minh được điều gì?
6. Vì sao seed không được đưa vào lịch sử early stop?
7. Vì sao trần token phải kiểm tra trước lời gọi, và vì sao dùng số byte thay vì số ký tự?
8. Vì sao kết quả `althistory.fandom.com` quan trọng với thiết kế defense?
