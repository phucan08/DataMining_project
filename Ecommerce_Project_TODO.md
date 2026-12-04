# TODO — Mining E-commerce Purchasing Behavior Using Association Rules and Customer Segmentation

## 0. Trạng thái và cách sử dụng

- [x] Chọn topic: **Mining E-commerce Purchasing Behavior Using Association Rules and Customer Segmentation**.
- [ ] Xác nhận tên đề tài với giảng viên theo thủ tục của lớp.

Đây là kế hoạch đề xuất, không phải rubric chính thức. Chưa chạy thực nghiệm, chưa có kết quả hoặc số liệu hiệu năng. Các công việc bên dưới chưa được thực hiện. Lịch mẫu là 4 tuần kể từ ngày bắt đầu; điền lại khi có deadline, số thành viên và yêu cầu chính thức.

**Cách theo dõi:** thêm người phụ trách, ngày dự kiến và đường dẫn bằng chứng vào từng việc. Chỉ đánh dấu hoàn thành khi có đầu ra kiểm tra được. Một người có thể kiêm nhiều vai trò.

## 1. Phạm vi đã đề xuất

**Mục tiêu:** khám phá sản phẩm thường được mua cùng nhau; phân khúc khách hàng theo lịch sử mua; tìm sự khác nhau về mẫu mua giữa các phân khúc và đề xuất cách ứng dụng.

**Ba câu hỏi nghiên cứu:**

1. RQ1: Những luật mua chung nào có đủ bằng chứng và ý nghĩa thực tế?
2. RQ2: RFM và K-means tạo ra những phân khúc khách hàng nào, có ổn định và giải thích được không?
3. RQ3: Luật theo từng phân khúc khác luật toàn bộ khách hàng như thế nào?

**Phần cốt lõi phải hoàn thành:** dữ liệu và nhật ký làm sạch; EDA; Apriori và FP-Growth; RFM và K-means; phân tích luật theo phân khúc; đánh giá, báo cáo, slide, mã chạy lại được.

**Phần mở rộng:** thử nghiệm gợi ý sản phẩm ngoại tuyến, thuật toán phân cụm thứ hai, dashboard hoặc demo. Nếu báo cáo tuyên bố gợi ý cá nhân hóa tốt hơn baseline thì đánh giá ngoại tuyến trở thành bắt buộc.

**Giới hạn:** phân tích dữ liệu lịch sử. Không tự kết luận một combo làm tăng doanh thu hoặc một đặc trưng gây ra hành vi mua. Chưa có thử nghiệm bán hàng thực tế.

## 2. Giai đoạn 1 — Xác nhận yêu cầu và viết proposal

### TODO

- [ ] Thu thập đề bài/rubric: deadline, quy mô nhóm, định dạng báo cáo, độ dài, thời gian trình bày, yêu cầu demo và cách nộp.
- [ ] Xác nhận có bắt buộc dùng Weka, tự cài đặt thuật toán, dùng một số thuật toán nhất định, hoặc sử dụng dữ liệu tự thu thập không.
- [ ] Xác nhận yêu cầu trích dẫn và khai báo công cụ hỗ trợ của môn học.
- [ ] Viết mô tả vấn đề, người sử dụng kết quả và quyết định mà kết quả có thể hỗ trợ.
- [ ] Chốt ba RQ ở trên; sửa theo phản hồi giảng viên nếu cần.
- [ ] Đọc ít nhất một nghiên cứu về RFM/customer segmentation và một tài liệu về association rules; ghi nguồn và điểm liên quan.
- [ ] Viết proposal khoảng 1–2 trang nếu lớp không quy định độ dài: bối cảnh, mục tiêu, dataset, phương pháp, đánh giá, đầu ra, lịch làm.
- [ ] Ghi rõ phạm vi cốt lõi và phần mở rộng; không đưa chatbot, thanh toán hoặc hệ thống bán hàng hoàn chỉnh vào phạm vi hiện tại.
- [ ] Phân công người phụ trách dữ liệu, luật kết hợp, phân khúc và báo cáo/kiểm chứng; mỗi đầu ra có người kiểm tra chéo nếu làm nhóm.
- [ ] Ghi lại những yêu cầu chưa rõ và xác nhận với giảng viên trước khi khóa phương pháp.

**Đầu ra:** proposal và bảng phân công. **Điều kiện chuyển bước:** hiểu tiêu chí chấm điểm và có phạm vi nhóm thực hiện được. Việc đăng ký/duyệt topic thực hiện theo quy định của lớp.

## 3. Giai đoạn 2 — Thiết lập dự án và lấy dữ liệu

### TODO

- [ ] Chọn UCI Online Retail làm dataset chính; đọc mô tả, điều kiện sử dụng và cách trích dẫn.
- [ ] Tải từ nguồn chính thức; lưu đường dẫn, ngày tải và mã băm SHA-256 của tệp.
- [ ] Giữ bản raw nguyên vẹn; mọi xử lý ghi sang bản mới.
- [ ] Đọc dữ liệu thực tế để xác nhận số dòng/cột, khoảng thời gian, kiểu dữ liệu và đơn vị tiền tệ; không thay việc kiểm tra bằng thông tin trên trang giới thiệu.
- [ ] Tạo từ điển dữ liệu cho InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country.
- [ ] Tạo các thư mục data/raw, data/processed, notebooks, src, configs, results/tables, results/figures, report, slides và demo nếu cần.
- [ ] Thiết lập Python, pandas, NumPy, scikit-learn, mlxtend, matplotlib/seaborn và openpyxl; chỉ thêm Streamlit khi có làm demo.
- [ ] Nếu môn bắt buộc Weka, lên cách xuất dữ liệu phù hợp và phân định bước nào làm trong Weka/Python.
- [ ] Ghi phiên bản Python và thư viện thực tế; tạo tệp môi trường có thể tái tạo.
- [ ] Tạo README mô tả mục tiêu, dữ liệu, cách thiết lập và thứ tự chạy.
- [ ] Tạo nơi lưu phiên bản code; không commit dữ liệu lớn hoặc thông tin tài khoản nếu không cần.

**Đầu ra:** dữ liệu raw, data dictionary, README và môi trường chạy được. **Điều kiện chuyển bước:** đọc lại được dữ liệu bằng một thao tác có ghi trong README.

## 4. Giai đoạn 3 — Kiểm tra và làm sạch dữ liệu

### TODO

- [ ] Kiểm tra missing values theo cột, kiểu dữ liệu, mã định danh, ngày giờ và các dòng không hợp lệ.
- [ ] Giữ InvoiceNo, StockCode, CustomerID dưới dạng mã định danh; tránh mất mã do ép số hoặc giá trị CustomerID dạng số thực.
- [ ] Kiểm tra hóa đơn hủy, Quantity <= 0, UnitPrice <= 0 và các bản ghi trả hàng/điều chỉnh.
- [ ] Lập chính sách riêng cho giao dịch mua và doanh thu hoàn trả; không xóa mọi số âm trước khi biết chúng biểu diễn gì.
- [ ] Với giỏ hàng cốt lõi, xây nhánh giao dịch mua hợp lệ, không gồm hủy/trả hàng và các dòng không thể coi là mua sản phẩm.
- [ ] Chốt Monetary là giá trị mua gộp hay giá trị ròng sau trả hàng. Phương án đơn giản: giá trị mua hợp lệ, ghi rõ chưa khấu trừ trả hàng; không gọi là doanh thu ròng.
- [ ] Kiểm tra dòng giống hệt và sản phẩm lặp trong một hóa đơn; phân biệt bản ghi trùng lỗi với các dòng mua hợp lệ trước khi loại.
- [ ] Kiểm tra mã phí vận chuyển, giảm giá và mã dịch vụ; loại hoặc tách theo chính sách có giải thích.
- [ ] Kiểm tra Description khác nhau cho cùng StockCode; dùng StockCode làm khóa sản phẩm, chọn tên hiển thị theo quy tắc nhất quán.
- [ ] Với dữ liệu thiếu CustomerID nếu có: loại khỏi RFM/phân tích theo khách hàng; cân nhắc giữ cho luật toàn cục nếu hóa đơn hợp lệ.
- [ ] Kiểm tra một InvoiceNo có thuộc nhiều khách hàng/ngày bất thường không; xử lý trước khi coi đó là một giỏ hàng.
- [ ] Kiểm tra ngoại lệ về số lượng, giá và giá trị đơn; không loại khách mua sỉ chỉ vì giá trị cao.
- [ ] Chốt phạm vi quốc gia: toàn bộ hay một thị trường chính; ghi lý do và ảnh hưởng đến khả năng khái quát.
- [ ] Ghi bảng audit theo đúng thứ tự xử lý: trước/sau mỗi bước, số dòng, hóa đơn, sản phẩm và khách hàng bị ảnh hưởng. Các nhóm lỗi có thể giao nhau.
- [ ] Xuất bảng giao dịch mua sạch và nhật ký làm sạch; đối chiếu một vài hóa đơn với raw.

**Đầu ra:** clean purchase transactions, cleaning log, bảng audit. **Điều kiện chuyển bước:** giải thích được vì sao mỗi nhóm dữ liệu bị loại/giữ và số liệu sau làm sạch khớp với code.

## 5. Giai đoạn 4 — EDA và thiết kế đánh giá theo thời gian

### TODO

- [ ] Thống kê số hóa đơn, khách hàng định danh, sản phẩm, giá trị mua hợp lệ và độ dài giỏ hàng.
- [ ] Vẽ số đơn/giá trị mua theo thời gian; đánh dấu tháng không đủ ngày để tránh so sánh sai.
- [ ] Phân tích sản phẩm phổ biến theo số hóa đơn chứa sản phẩm; phân biệt với tổng Quantity.
- [ ] Phân tích phân phối giá trị đơn, số sản phẩm mỗi đơn, số đơn mỗi khách hàng và mức tập trung giá trị mua.
- [ ] Phân tích quy mô theo quốc gia và dấu hiệu khách mua sỉ.
- [ ] Viết nhận xét từ từng biểu đồ; phân biệt quan sát trong dữ liệu với giả thuyết cần kiểm tra.
- [ ] Chốt các mốc T0 < T1 < T2 < T3 dựa trên ngày và lượng dữ liệu thực tế: discovery/train [T0,T1), validation [T1,T2), final test [T2,T3).
- [ ] Có thể bắt đầu từ tỷ lệ thời gian khoảng 60/20/20, nhưng chọn ngày cụ thể sau khi kiểm tra mật độ giao dịch. Lưu ngày vào cấu hình.
- [ ] Giữ nguyên toàn bộ hóa đơn trong một giai đoạn; không chia ngẫu nhiên từng dòng hàng.
- [ ] Chốt danh sách sản phẩm, phép biến đổi, ngưỡng và đặc trưng chỉ từ discovery/train; dùng validation để chọn cấu hình.
- [ ] Dành final test cho một lần đánh giá sau khi khóa phương pháp; không dùng test để sửa min_support, chọn K hoặc đặt lại quy tắc lọc.
- [ ] Với kế hoạch đơn giản, giữ nguyên mô hình và phân khúc đã học trước T1 cho cả validation/test; chỉ đánh giá luật theo phân khúc trên khách có hồ sơ trước T1, báo cáo khách mới riêng.
- [ ] Phân biệt EDA mô tả toàn kỳ với kết quả đánh giá ngoài giai đoạn khai phá; nếu EDA toàn kỳ ảnh hưởng lựa chọn phương pháp, không gọi test là hoàn toàn chưa từng xem.

**Đầu ra:** bộ hình EDA, bảng tóm tắt và evaluation protocol có ngày cụ thể. **Điều kiện chuyển bước:** xác định được dữ liệu nào dùng khám phá/chọn cấu hình và dữ liệu nào giữ lại.

## 6. Giai đoạn 5 — Tạo dữ liệu giỏ hàng và RFM

### A. Giỏ hàng

- [ ] Gom theo InvoiceNo, dùng StockCode làm item; gộp các dòng sản phẩm hợp lệ trong cùng hóa đơn.
- [ ] Tạo biểu diễn nhị phân: có sản phẩm = 1, không có = 0; số lượng mua không làm một sản phẩm xuất hiện nhiều lần.
- [ ] Kiểm tra thủ công một vài hóa đơn và tổng số giỏ sau chuyển đổi.
- [ ] Báo cáo giỏ một sản phẩm; chỉ loại nếu đã định nghĩa rõ tập phân tích và mẫu số support.
- [ ] Nếu lọc sản phẩm hiếm để tiết kiệm tài nguyên, chọn ngưỡng từ train; ghi mức dữ liệu bị loại và giữ mẫu số giao dịch nhất quán.
- [ ] Ước lượng kích thước ma trận; ưu tiên biểu diễn thưa nếu cần. Lưu ánh xạ mã sản phẩm–tên.

### B. RFM theo khách hàng

- [ ] Tại cutoff T1, đặt reference date nhất quán và chỉ dùng lịch sử trước T1.
- [ ] Tính Recency = số ngày từ lần mua gần nhất đến reference date; giá trị thấp nghĩa là mua gần đây hơn.
- [ ] Tính Frequency = số InvoiceNo mua hợp lệ khác nhau; không dùng số dòng sản phẩm.
- [ ] Tính Monetary = tổng Quantity × UnitPrice theo chính sách giá trị mua đã chốt.
- [ ] Xuất một dòng cho mỗi CustomerID; kiểm tra tay vài khách có ít/nhiều đơn.
- [ ] Vẽ phân phối R/F/M, kiểm tra giá trị không hợp lệ và ngoại lệ.
- [ ] Thử biến đổi log1p khi phù hợp với phân phối và miền giá trị; không áp dụng mù quáng cho Monetary âm.
- [ ] Chuẩn hóa trước K-means; chỉ fit phép biến đổi và scaler trên dữ liệu discovery/train.
- [ ] Lưu bảng RFM gốc, bảng đã biến đổi và định nghĩa/cấu hình đặc trưng.

**Đầu ra:** invoice-item matrix và customer-RFM table. **Điều kiện chuyển bước:** hai bảng biểu diễn đúng hai đơn vị phân tích khác nhau: hóa đơn và khách hàng.

## 7. Giai đoạn 6 — Khai phá luật kết hợp toàn cục

### TODO

- [ ] Ôn và ghi công thức support, confidence, lift; tính tay một ví dụ nhỏ để kiểm tra code.
- [ ] Chạy thử Apriori trên dữ liệu nhỏ để xác nhận luồng xử lý; không dùng kết quả thử làm kết quả cuối.
- [ ] Chọn một tập nhỏ min_support và giới hạn độ dài itemset phù hợp với số giỏ/tài nguyên; biểu diễn thêm ngưỡng bằng số giỏ tối thiểu.
- [ ] Chạy Apriori và FP-Growth trên cùng dữ liệu, item vocabulary, min_support và max_len.
- [ ] Đối chiếu frequent itemsets/support sau chuẩn hóa thứ tự; với cùng điều kiện phải kỳ vọng cùng kết quả khai phá. Nếu khác, kiểm tra cấu hình, dữ liệu và sai số số thực trước.
- [ ] Ghi thời gian khai phá itemsets riêng với thời gian sinh luật; nếu đo bộ nhớ, ghi phương pháp đo và giới hạn của nó.
- [ ] Lặp đo thời gian vài lần khi khả thi, dùng cùng môi trường và báo cáo cách tổng hợp; không suy ra thuật toán luôn nhanh hơn từ một lần chạy.
- [ ] Nếu Apriori quá chậm/tốn RAM, giới hạn thời gian và báo cáo cấu hình không hoàn thành; so sánh trên cùng một tập con có thể tái tạo, không dùng hai tập dữ liệu khác nhau.
- [ ] Sinh luật và lọc theo confidence, lift, số giỏ hỗ trợ và độ dài vế luật.
- [ ] Kiểm tra luật hiếm có lift cao, luật dư thừa và luật khó áp dụng; không chỉ sắp xếp theo lift rồi chọn vài dòng đầu.
- [ ] Chọn tham số bằng train/validation và ghi lại mọi cấu hình đã thử.
- [ ] Cố định các luật được chọn, tính lại số đếm/support/confidence/lift trên giai đoạn giữ lại; đánh dấu khi mẫu số bằng 0 hoặc bằng chứng quá ít thay vì coi là 0 tùy tiện.
- [ ] Chọn 5–10 luật tiêu biểu nếu dữ liệu hỗ trợ; giải thích mã sản phẩm bằng tên và ý nghĩa kinh doanh, không ép đủ số luật nếu chất lượng thấp.
- [ ] Lưu bảng itemsets, luật đầy đủ, luật đã lọc, benchmark và biểu đồ độ nhạy theo ngưỡng.

**Đầu ra:** bảng luật toàn cục, bảng Apriori–FP-Growth và phần trả lời RQ1. **Điều kiện chuyển bước:** luật kiểm tra được bằng số đếm thực tế; khác biệt hiệu năng không bị nhầm với khác biệt chất lượng luật.

## 8. Giai đoạn 7 — Phân khúc khách hàng bằng RFM và K-means

### TODO

- [ ] Chạy K-means trên RFM đã xử lý, ghi random seed và cấu hình khởi tạo thực tế.
- [ ] Thử một dải K nhỏ, ví dụ 2–8 nếu số khách và kích thước cụm cho phép.
- [ ] Ghi inertia/elbow, silhouette score và quy mô cụm; nếu lấy mẫu tính silhouette, lưu cách lấy mẫu và seed.
- [ ] Thử vài seed để kiểm tra độ ổn định; so sánh phân hoạch bằng chỉ số phù hợp như ARI, không so trực tiếp số nhãn cụm.
- [ ] Kiểm tra một số lựa chọn biến đổi/ngoại lệ hợp lý; chỉ giữ số thử nghiệm vừa sức và ghi rõ dữ liệu dùng lựa chọn.
- [ ] Chọn K bằng cả độ phân tách, độ ổn định, kích thước và khả năng giải thích; không chọn chỉ vì biểu đồ đẹp hoặc silhouette cao nhất.
- [ ] Lập bảng theo cụm: số khách, tỷ lệ khách, median R/F/M gốc, tỷ trọng giá trị mua; chỉ số gốc phục vụ diễn giải.
- [ ] Đặt tên dựa trên đặc trưng thực tế, ví dụ “mua gần đây, thường xuyên, giá trị cao” nếu số liệu ủng hộ.
- [ ] Nếu gọi một nhóm là “lâu chưa quay lại”, chỉ mô tả Recency; không coi đó là nhãn churn đã được xác minh.
- [ ] Vẽ boxplot RFM theo cụm và một hình tổng quan cụm; nếu dùng PCA 2D, nói rõ đây là phép chiếu minh họa.
- [ ] Lưu model, scaler, bảng CustomerID–cluster và cấu hình; có khả năng gán lại cùng dữ liệu ra cùng kết quả.
- [ ] Nếu thử Agglomerative/DBSCAN, đặt là mở rộng; không mặc định thuật toán nào cũng gán được khách mới theo cách giống K-means.

**Đầu ra:** bảng hồ sơ cụm, hình phân khúc và phần trả lời RQ2. **Điều kiện chuyển bước:** giải thích được các cụm bằng RFM gốc; không báo cáo accuracy như thể có nhãn phân khúc đúng sẵn.

## 9. Giai đoạn 8 — Kết hợp luật và phân khúc

### TODO

- [ ] Join hóa đơn train với CustomerID–cluster; kiểm tra số hóa đơn không join được và nguyên nhân.
- [ ] Giữ nhánh luật toàn cục trên toàn bộ giỏ hợp lệ; để so sánh với luật phân khúc công bằng, xây thêm luật toàn cục trên cùng cohort khách định danh đủ điều kiện.
- [ ] Thống kê số giỏ/khách mỗi cụm trước khi khai phá; đánh dấu cụm quá ít dữ liệu.
- [ ] Khai phá luật riêng cho từng cụm; chọn ngưỡng theo lượng bằng chứng và ghi cả support tương đối lẫn số giỏ tuyệt đối.
- [ ] So sánh luật xuất hiện chung, luật chỉ thấy rõ trong một cụm và sự khác biệt confidence/lift có đủ số giỏ hỗ trợ.
- [ ] Khi kiểm tra giai đoạn sau, dùng nhãn cụm được xác định từ lịch sử trước T1; không tạo RFM bằng cách nhìn cả tương lai rồi gán ngược cho quá khứ.
- [ ] Tính lại độ hỗ trợ của các luật cố định trong từng phân khúc ở validation/test; báo cáo nhóm thiếu dữ liệu và khách mới.
- [ ] Đề xuất một vài ứng dụng gắn với kết quả: combo, gợi ý mua kèm, phân tích nhóm hàng; tách rõ quan sát, giả thuyết và hành động cần thử nghiệm.
- [ ] Nếu luật theo cụm không tốt hơn/không ổn định hơn, trình bày kết quả đó và nguyên nhân có thể có; không ép kết luận theo kỳ vọng.

**Đầu ra:** bảng global vs segment rules và phần trả lời RQ3. **Điều kiện chuyển bước:** hai nhánh phân tích được liên kết bằng kết quả, có đối chiếu trên cohort tương thích.

## 10. Giai đoạn 9 — Mở rộng đánh giá gợi ý sản phẩm (có điều kiện)

Thực hiện nếu có thời gian; bắt buộc nếu muốn tuyên bố mô hình cải thiện hiệu quả gợi ý. Đánh giá dưới đây đo khả năng hoàn thiện giỏ hàng ngoại tuyến, không đo thứ tự click thực tế hay doanh thu tăng thêm.

- [ ] Chốt ba phương án: sản phẩm phổ biến từ train, luật toàn cục và luật theo phân khúc.
- [ ] Dùng cùng tập khách/giỏ đủ điều kiện, candidate products, K và chính sách fallback cho mọi phương án.
- [ ] Trên mỗi giỏ giữ lại có ít nhất hai sản phẩm hợp lệ, ẩn một hoặc một số sản phẩm bằng quy tắc cố định/seed; phần còn lại là giỏ đầu vào.
- [ ] Không đưa sản phẩm đã nhìn thấy vào danh sách gợi ý; xử lý trùng và chốt cách gộp điểm của nhiều luật.
- [ ] Chọn K và cách xếp hạng trên validation; khóa cấu hình trước final test.
- [ ] Xác định rõ Recall@K, HitRate@K, Precision@K và coverage; ghi quy ước mẫu số và trường hợp gợi ý ít hơn K.
- [ ] Với một sản phẩm bị ẩn mỗi giỏ, nêu rằng HitRate@K và Recall@K trùng về giá trị, không coi là hai bằng chứng độc lập.
- [ ] Báo cáo giỏ một sản phẩm, sản phẩm mới ngoài vocabulary train, khách mới, trường hợp không có luật khớp và tỷ lệ dùng fallback.
- [ ] So sánh global/segment trên cùng cohort khách có hồ sơ trước cutoff; báo cáo riêng hiệu quả toàn bộ hệ thống có fallback.
- [ ] Nếu số mẫu cho phép, bootstrap theo khách hàng để ước lượng độ bất định, vì nhiều hóa đơn của cùng khách không độc lập hoàn toàn.
- [ ] Lưu bảng đánh giá tổng thể/theo phân khúc, số trường hợp hợp lệ và ví dụ lỗi điển hình.

**Đầu ra:** bảng baseline comparison và mô tả protocol đủ để tái tạo.

## 11. Giai đoạn 10 — Demo và kiểm chứng khả năng chạy lại

### Demo — tùy rubric và thời gian

- [ ] Nếu cần demo, chọn một luồng nhỏ: chọn giỏ hàng, xem luật/gợi ý; chọn khách mẫu, xem RFM và phân khúc.
- [ ] Hiển thị tên sản phẩm, các chỉ số luật và giải thích ngắn; chỉ hiển thị phân khúc khi khách có hồ sơ hợp lệ.
- [ ] Xử lý đầu vào rỗng, sản phẩm không có luật và khách mới bằng thông báo/fallback đã chốt.
- [ ] Tải kết quả đã huấn luyện thay vì chạy khai phá nặng mỗi lần bấm.
- [ ] Thử demo trong điều kiện không có mạng nếu nguồn dữ liệu và model đã được chuẩn bị.

### Kiểm chứng bắt buộc

- [ ] Xóa phụ thuộc vào biến còn sót trong notebook: restart kernel và chạy theo đúng thứ tự.
- [ ] Kiểm tra các bất biến có ý nghĩa: hóa đơn không vắt qua split, mỗi khách có một dòng RFM, Frequency đếm hóa đơn, support dùng đúng mẫu số, đặc trưng không vượt cutoff.
- [ ] Đối chiếu mẫu support/confidence/lift và RFM tính tay với code.
- [ ] Chạy toàn bộ quy trình từ raw đến các bảng/hình chính theo README, tốt nhất bằng môi trường mới hoặc người khác kiểm tra.
- [ ] Ghi config, seed, phiên bản, thời gian chạy và artifact của lần chạy chính thức; không trộn kết quả từ nhiều cấu hình không ghi nhận.
- [ ] Kiểm tra mọi số liệu trong báo cáo có đường dẫn về bảng/hình tạo bởi code; chỉ làm tròn ở bước trình bày.

**Đầu ra:** quy trình tái tạo được; demo chạy được nếu thuộc phạm vi. **Điều kiện chuyển bước:** một người đọc README có thể tạo lại kết quả chính.

## 12. Giai đoạn 11 — Viết báo cáo và hoàn thiện tài liệu

Viết dần từ tuần đầu, cập nhật kết quả sau mỗi giai đoạn; không chờ chạy xong toàn bộ mới bắt đầu.

- [ ] Viết Abstract cuối cùng, phản ánh đúng mục tiêu, phương pháp, kết quả thực đo và giới hạn.
- [ ] Viết Introduction: vấn đề, ba RQ, phạm vi và đóng góp ở mức project môn học.
- [ ] Viết Related Work và nền tảng: association rules, Apriori/FP-Growth, RFM và K-means; trích dẫn nguồn đã đọc.
- [ ] Viết Dataset & Preprocessing: nguồn, từ điển dữ liệu, cleaning audit, hoàn trả/hủy, cohort và sơ đồ xử lý.
- [ ] Viết Methodology: giỏ hàng, RFM, biến đổi, chia thời gian, thuật toán, ngưỡng và cách kết hợp phân khúc–luật.
- [ ] Viết Experimental Setup: môi trường, seed, cấu hình, metric và protocol chọn tham số.
- [ ] Viết Results trả lời từng RQ bằng bảng/hình và con số thực tế.
- [ ] Viết Discussion: insight, lỗi điển hình, đánh đổi tài nguyên, độ ổn định và điểm mà kết quả chưa chứng minh.
- [ ] Viết Limitations: một nhà bán lẻ, khoảng thời gian hữu hạn, tính mùa vụ, khách mua sỉ, dữ liệu thiếu/ngoại lệ thực tế, cold start và giới hạn đánh giá ngoại tuyến.
- [ ] Viết Conclusion & Future Work bám kết quả; nếu chưa đánh giá gợi ý thì không khẳng định cải thiện cá nhân hóa.
- [ ] Bổ sung bảng phân công/đóng góp và phụ lục tham số nếu môn yêu cầu.
- [ ] Rà soát chú thích hình, đơn vị, thuật ngữ, nguồn, mục lục, tham chiếu chéo và định dạng theo mẫu môn học.
- [ ] Đối chiếu toàn bộ số liệu giữa notebook, report, slide và demo.
- [ ] Xuất bản PDF, mở từng trang kiểm tra khả năng đọc, bảng tràn, hình mờ và thiếu công thức.

**Bộ bảng/hình nên có:** cleaning audit; EDA theo thời gian; benchmark Apriori–FP-Growth; luật tiêu biểu; chọn K; hồ sơ RFM từng cụm; so sánh global–segment; baseline comparison nếu có đánh giá gợi ý.

**Đầu ra:** báo cáo bản chỉnh sửa và PDF cuối cùng, tài liệu tham khảo, phụ lục. **Điều kiện chuyển bước:** mọi kết luận có bằng chứng và đúng giới hạn phương pháp.

## 13. Giai đoạn 12 — Chuẩn bị bảo vệ, nộp bài và kết thúc

- [ ] Tạo slide theo thời lượng lớp: vấn đề/RQ, dữ liệu, phương pháp, kết quả chính, giới hạn và kết luận.
- [ ] Ưu tiên biểu đồ/bảng kết quả; tránh dành phần lớn thời gian giải thích lý thuyết chung hoặc giao diện.
- [ ] Chuẩn bị trả lời: vì sao chọn dataset, tại sao dùng RFM, vì sao chuẩn hóa, vì sao chọn K, ý nghĩa lift, xử lý returns thế nào, tránh leakage ra sao, luật theo cụm có thêm giá trị gì.
- [ ] Chuẩn bị giải thích vì sao Apriori và FP-Growth có thể cho cùng luật nhưng thời gian chạy khác nhau.
- [ ] Chuẩn bị trả lời về khách mới, giỏ nhỏ, sản phẩm hiếm, ngoại lệ và những kết luận chưa thể rút ra.
- [ ] Tập trình bày bấm giờ; nếu làm nhóm, mỗi người hiểu toàn bộ luồng và phụ trách phần được phân công.
- [ ] Chuẩn bị ảnh/video demo dự phòng nếu rubric yêu cầu hoặc cho phép; không tạo bằng chứng kết quả giả.
- [ ] Chốt bản cuối; tách kết quả chính thức khỏi lần thử và tệp tạm.
- [ ] Đóng gói code/notebook, môi trường, config, README, report, slide và bảng/hình cần thiết.
- [ ] Đưa hướng dẫn tải dữ liệu hoặc dữ liệu được phép phân phối vào gói; kiểm tra giới hạn dung lượng nơi nộp.
- [ ] Giải nén gói vào thư mục khác và thử đường dẫn/tệp bắt buộc; không để đường dẫn tuyệt đối chỉ có trên máy tác giả.
- [ ] Kiểm tra rubric lần cuối, tên tệp, thông tin nhóm, định dạng và deadline theo giờ của lớp.
- [ ] Tự nộp qua kênh môn học hoặc nhờ hỗ trợ khi đã có hướng dẫn cụ thể; kiểm tra trạng thái nộp và lưu xác nhận.
- [ ] Sao lưu bản đã nộp, mã phiên bản, dữ liệu/config và kết quả chính thức; chuẩn bị phiên bảo vệ.
- [ ] Sau bảo vệ, ghi nhận phản hồi; nếu có yêu cầu sửa, cập nhật và nộp lại đúng phiên bản, lưu xác nhận mới.

**Project chỉ kết thúc khi:** hoàn thành bài theo rubric, chạy lại được, báo cáo/slide thống nhất, nộp thành công, bảo vệ xong nếu có và xử lý các yêu cầu sửa bắt buộc.

## 14. Lịch 4 tuần tham khảo

| Thời gian | Công việc chính | Mốc kiểm tra |
|---|---|---|
| Tuần 1 | Yêu cầu/proposal, môi trường, dữ liệu, làm sạch, EDA, thiết kế split | Có dữ liệu sạch, audit, RQ và protocol đánh giá |
| Tuần 2 | Biểu diễn giỏ hàng/RFM, Apriori–FP-Growth, K-means | Có luật toàn cục và hồ sơ cụm ban đầu |
| Tuần 3 | Luật theo phân khúc, kiểm tra giai đoạn giữ lại, phân tích lỗi; đánh giá gợi ý nếu thuộc phạm vi | Khóa cấu hình và có kết quả chính thức |
| Tuần 4 | Chạy lại toàn bộ, hoàn thiện report, slide, demo theo yêu cầu, tập bảo vệ | Gói nộp hoàn chỉnh; dành 2–3 ngày cuối làm dự phòng nếu lịch cho phép |

Lịch này là mẫu phân bổ công việc, không phải cam kết thời gian chạy hay đánh giá khối lượng chính xác cho nhóm chưa biết quy mô.

## 15. Khi thiếu thời gian, ưu tiên theo thứ tự

1. Bảo đảm dữ liệu đúng, audit rõ, RQ và protocol không bị leakage.
2. Hoàn thành luật toàn cục, RFM/K-means và phân tích luật theo cụm.
3. Đánh giá, phân tích giới hạn và chạy lại kết quả chính.
4. Hoàn thiện report, slide và nộp bài đúng yêu cầu.
5. Làm demo nhỏ nếu bắt buộc; nếu không, ưu tiên sau phần nghiên cứu.
6. Cắt thuật toán phân cụm bổ sung, giao diện cầu kỳ hoặc thử tham số quá rộng trước khi cắt các bước cốt lõi.

## 16. Năm việc nên làm đầu tiên

- [ ] Lấy rubric, deadline và yêu cầu công cụ của môn.
- [ ] Viết proposal một bản ngắn theo ba RQ.
- [ ] Tải Online Retail, giữ raw và tạo data dictionary.
- [ ] Tạo notebook kiểm tra chất lượng dữ liệu và cleaning audit.
- [ ] Chốt chính sách giao dịch hợp lệ, phạm vi quốc gia và các mốc thời gian đánh giá.

## 17. Nguồn chính thức để tham khảo

- UCI Online Retail: https://archive.ics.uci.edu/dataset/352/online+retail
- Nghiên cứu gốc RFM liên kết trên trang UCI: “Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining” (Chen, Sain, Guo, 2012). Cần đọc trước khi trích dẫn nội dung.
- mlxtend association rules: https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/
- mlxtend Apriori: https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/apriori/
- mlxtend FP-Growth: https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/fpgrowth/
- scikit-learn clustering: https://scikit-learn.org/stable/modules/clustering.html

Các ngưỡng, K, tỷ lệ thời gian và cấu trúc thư mục trong checklist là đề xuất triển khai; phải chốt dựa trên rubric và dữ liệu thực tế, không phải kết quả đã thực nghiệm.
