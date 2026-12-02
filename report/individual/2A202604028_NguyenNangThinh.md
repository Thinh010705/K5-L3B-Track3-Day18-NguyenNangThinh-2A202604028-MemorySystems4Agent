# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ tên: Nguyễn Năng Thịnh
- MSSV: 2A202604028
- Link repo: https://github.com/Thinh010705/K5-L3B-Track3-Day18-NguyenNangThinh-2A202604028-MemorySystems4Agent
- Commit code đã chạy: 08c526478873654e6d1016ab3a71903a2981a354
- Python, hệ điều hành, lệnh cài đặt và chạy: Python 3.12.4, macOS/Darwin 27.0.0 arm64, pytest 8.4.2. Lần này dùng Python có sẵn, chưa tạo `.venv`. Pytest toàn cục tự nạp plugin cần socket, nên chạy offline với `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. `python3 lab/tools/check_frozen.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 lab/tools/test_lab.py -q`; `python3 lab/src/benchmark.py`. Demo live B3 dùng `LLM_PROVIDER=openai LLM_MODEL=gpt-6-luna LAB_FORCE_OFFLINE=0 python3 lab/tests/student/live_bonus_demo.py` với API key trong biến môi trường, không ghi key vào lệnh hoặc log.

## Thiết kế CP1–CP3

`BaselineAgent` giữ user/assistant messages trong RAM theo cặp user và thread. Nó trả lời từ lịch sử của thread hiện tại, quên ở thread mới và không tạo `User.md`. `AdvancedAgent` dùng recent messages, summary của lịch sử đã compact và hồ sơ `User.md` bền vững theo user. Mỗi lượt Advanced trích fact, cập nhật hồ sơ, thêm user message, đo prompt, tạo response, thêm assistant message rồi cộng counter. Khi summary cũ mâu thuẫn, fact trong hồ sơ được ưu tiên.

`estimate_tokens` trả 0 cho chuỗi rỗng, còn lại ước lượng `ceil(len(text.strip()) / 4)`; hai agent dùng cùng hàm. `UserProfileStore` ghi UTF-8, edit đúng một lần và dùng SHA-256 của user ID làm tên thư mục để tránh đụng tên trên hệ thống file không phân biệt chữ hoa/thường. ID không an toàn bị từ chối và đường dẫn sau `resolve()` phải nằm trong root profile.

`extract_profile_updates` bỏ câu hỏi, kể cả mẫu “là gì” thiếu dấu `?`; nó phân biệt nơi ở với nơi đi họp và nghề thật với câu đùa. Correction cập nhật giá trị mới thay giá trị cũ; mối quan tâm được gộp khi người dùng chỉ nhắc lại một phần. `CompactMemoryManager` giữ đúng recent messages cấu hình, chuyển phần cũ thành fact và ghi chú ngắn, kế thừa fact qua nhiều lần compact; counter chỉ tăng khi thật sự có phần cũ bị nén.

## Hai bảng benchmark CP4

Số liệu lấy trực tiếp từ [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Hai lần chạy với state tạm sạch cho kết quả giống nhau.

### Standard — 10 conversations, 101 turns, 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2415 | 11026 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2660 | 17507 | 1.00 | 5.00 | 258 | 0 |

### Long-Context Stress — 1 conversation, 16 turns, 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2587 | 21748 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2647 | 7843 | 1.00 | 5.00 | 189 | 7 |

`Agent tokens only` cộng ước lượng token user message và assistant response mới ở mọi lượt, gồm recall. `Prompt tokens processed` cộng context thực sự đưa vào từng lượt: toàn bộ lịch sử của Baseline; profile, summary và recent messages của Advanced. User message hiện tại được tính một lần. Mỗi câu recall dùng thread mới ngay sau conversation tương ứng. `Memory growth` là tổng byte hồ sơ sau trừ trước suite; `Compactions` cộng trên mọi thread training và recall. State tạm riêng cho từng suite và agent.

`recall_points` chuẩn hóa NFC và `casefold`: đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có hoặc expected rỗng = 0. Cross-session recall là trung bình các câu. **Công thức quality:** response rỗng = 0; response khác rỗng = `1 + 4 × recall_points`, trong khoảng 1–5. Đây là heuristic bao phủ chuỗi, không phải đánh giá ngữ nghĩa.

## Phân tích và test CP5

Advanced đọc lại `User.md` sau khi tạo instance mới nên nhớ qua phiên; Baseline không có nguồn nhớ đó. Test correction xác nhận câu trả lời chứa nơi ở/nghề mới và không chứa giá trị cũ hoặc nhiễu. Hai user dùng cùng tên thread vẫn tách lịch sử và hồ sơ.

Ở Standard, Advanced xử lý 17.507 prompt token so với 11.026 của Baseline vì phải mang hồ sơ vào nhiều thread ngắn, trong khi chưa compact. Ở Stress, Advanced xử lý 7.843 so với 21.748, giảm khoảng **63,9%** với 7 lần compact. Chi phí đi kèm là hồ sơ tăng 189 byte và token hội thoại có thể cao hơn vì câu trả lời chứa nhiều fact. Đây là ước lượng offline, không phải hóa đơn API.

Năm test cốt lõi ở [`test_agents.py`](../../lab/tests/student/test_agents.py) kiểm tra CRUD và an toàn đường dẫn; compact giữ fact cũ và recent messages; Advanced nhớ correction qua instance mới trong khi Baseline quên; prompt load giảm ở thread dài; cách giới thiệu tên bằng “tôi” và chuyển nơi ở, đồng thời không nhầm chuyến du lịch với nơi ở. Test dùng câu ngoài dataset. Log core: **27 passed** ([`pytest-core.txt`](../../lab/results/pytest-core.txt)); log cá nhân gồm core và bonus: **9 passed** ([`pytest-student.txt`](../../lab/results/pytest-student.txt)); chạy toàn bộ: **56 passed**.

Một lỗi được phát hiện khi thử recall mẫu: câu hỏi không có `?` từng bị lưu thành “Đồ uống yêu thích: gì”. Sau khi sửa quy tắc trích fact, 17/17 câu recall mẫu chứa đủ chuỗi kỳ vọng. So khớp chuỗi vẫn có thể cho điểm cao khi response lẫn fact cũ sai. Summary heuristic cũng có thể bỏ sót chi tiết hiếm hoặc cách diễn đạt chưa được nhận diện.

## Bonus và tự đánh giá

**B1 — Confidence threshold:** `extract_profile_candidates` gán điểm 0,4 cho câu bất định như “Có lẽ mình đang sống ở Huế”, 0,95 cho lời khẳng định trực tiếp có “mình/tôi/hiện”, và 0,8 cho khẳng định còn lại. `AdvancedAgent` chỉ ghi `User.md` khi điểm đạt `config.confidence_threshold`. Test đối chứng xác nhận ngưỡng 0,7 bỏ câu bất định nhưng nhận lời khẳng định, còn ngưỡng 0,3 nhận cùng câu bất định.

**B2 — Memory decay:** đặt `MEMORY_DECAY_TURNS=2` để xóa fact sau hai user turn không được nhắc lại; mặc định `0` nghĩa là tắt. `DecayMeta.json` cạnh `User.md` lưu số lượt và lượt cuối fact được khẳng định, nên tạo agent instance mới vẫn tiếp tục đúng bộ đếm. Test xác nhận fact hết hạn qua instance mới, còn nhắc lại fact sẽ đặt lại bộ đếm. Đối chứng khi tắt decay giữ fact. Rủi ro: fact còn đúng nhưng lâu không được nói lại sẽ bị quên; metadata chiếm thêm byte nhưng phép đo `Memory growth` của core chỉ tính `User.md`.

**B3 — Live mode:** hai agent có đường đi live dùng `build_chat_model(config.model)` và `.invoke(...)`; Advanced đưa hồ sơ, summary và recent messages vào prompt. Test với model giả xác nhận đường đi và việc `force_offline=True` không gọi model. [`live_bonus_demo.py`](../../lab/tests/student/live_bonus_demo.py) đã chạy bốn lời gọi OpenAI `gpt-6-luna` bằng dữ liệu giả. Log thật ở [`live-bonus.txt`](../../lab/results/live-bonus.txt):

| Agent | Chế độ | Recall | Agent tokens ước lượng | Prompt tokens ước lượng | Profile bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | Offline | 0.00 | 37 | 21 | 0 |
| Baseline | Live | 0.00 | 67 | 21 | 0 |
| Advanced | Offline | 1.00 | 35 | 45 | 49 |
| Advanced | Live | 1.00 | 44 | 135 | 49 |

Đây chỉ là một ca tổng hợp; live model có thể trả lời sai ở ca khác. Các cột token vẫn dùng estimator của bài, không phải số token do API tính phí. Theo [bảng giá OpenAI](https://developers.openai.com/api/docs/models/gpt-6-luna), `gpt-6-luna` tính theo token đầu vào/đầu ra; log không có hóa đơn hoặc usage thực nên không suy ra chi phí chính xác. Rủi ro gồm phí API, phụ thuộc dịch vụ và profile sai dẫn đến response sai. Môi trường này cần đặt `Accept-Encoding: identity` trong demo để tránh lỗi bộ giải nén HTTP của thư viện đang cài; đó là điều kiện tái hiện live run.

Log bonus có **4 passed** ở [`pytest-bonus.txt`](../../lab/results/pytest-bonus.txt). Bảng dưới đây là **tự đánh giá tạm thời**, không phải điểm của TA. Test xanh chứng minh các ca đã kiểm tra, nhưng TA còn đọc code và hỏi cách giải thích.

| Mã | Tự chấm | Bằng chứng và lý do |
| --- | ---: | --- |
| C1 | 5/5 | Estimator trả 0 cho chuỗi rỗng, số nguyên dương cho chuỗi có nội dung; hai agent dùng chung hàm; test CP1 pass. |
| C2 | 10/10 | `UserProfileStore` đọc/ghi/edit một lần, tách user và chặn đường dẫn thoát root; test CRUD/path pass. |
| C3 | 15/15 | Compact giữ recent, summary còn fact cũ qua nhiều lần nén; Stress có 7 compaction và prompt load giảm. |
| C4 | 10/10 | Baseline nhớ trong thread cũ, quên ở thread mới, không tạo `User.md`; token và prompt counter được test. |
| C5 | 15/15 | Advanced đọc hồ sơ sau khi tạo instance mới; test xác nhận prompt tính profile, summary và recent. |
| C6 | 10/10 | Test correction, câu hỏi, nơi đi họp, câu đùa và user isolation đều pass; response không chứa fact cũ ở ca kiểm tra. |
| C7 | 10/10 | Hai bảng đủ sáu chỉ số; recall chuẩn hóa NFC/casefold và quality có công thức 0–5, nêu rõ giới hạn. |
| C8 | 10/10 | Benchmark dùng cùng input, recall ngay sau từng conversation trên thread mới, tính cả recall và state tạm; hai lần chạy trùng kết quả. |
| C9 | 5/5 | Năm test cốt lõi có assertion kết quả thực, cộng bốn test bonus; log student có 9 passed. |
| C10 | 10/10 | Báo cáo đúng tên, có hai bảng, phân tích, log và khai báo AI. |
| **Tổng bắt buộc** | **100/100** | |

| Bonus | Tự chấm | Bằng chứng và giới hạn |
| --- | ---: | --- |
| B1 | 3/3 | Test so ngưỡng 0,7 và 0,3 trên fact bất định/khẳng định trực tiếp; chỉ fact đủ confidence được ghi vào `User.md`. |
| B2 | 3/3 | Test decay theo số lượt, giữ bộ đếm qua instance mới và làm mới khi fact được khẳng định lại; có đối chứng tắt decay. |
| B3 | 4/4 | Test model giả và log bốn lời gọi live bằng dữ liệu giả, so cùng ca offline/live, nêu chi phí/rủi ro. Kết quả chỉ đại diện một model và một ca. |
| **Tổng bonus** | **10/10** |  |

## AI, tài liệu tham khảo và khó khăn

Đã dùng **OpenAI Codex** hỗ trợ đọc đề, chẩn đoán lỗi và soạn bản báo cáo này. Không tạo số liệu giả: mọi số ở hai bảng và log đều từ chương trình đã chạy.

Nguồn tham khảo: `README.md`, `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`, test cố định có sẵn, [tài liệu chat model của LangChain](https://docs.langchain.com/oss/python/integrations/chat/amazon_nova) cho `.invoke(messages)`, và [tài liệu OpenAI `gpt-6-luna`](https://developers.openai.com/api/docs/models/gpt-6-luna) cho model/giá. Không dùng model API cho phần bắt buộc. Khó khăn kỹ thuật: phân biệt câu hỏi thiếu dấu hỏi với lời khẳng định, giữ fact đúng khi có correction/nhiễu, đo prompt sau compact mà không đếm đôi, và tránh plugin pytest toàn cục cần socket hoặc bộ giải nén lỗi trong môi trường đang dùng.
