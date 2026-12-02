# OpenClaw - Web-Based Stock Quant Dashboard

Ứng dụng này là một web app Flask cho phân tích kỹ thuật định lượng thị trường chứng khoán Việt Nam.

## Chức năng chính
- Tải dữ liệu từ `vnstock` cho cổ phiếu Viet Nam và VN-Index.
- Tính toán Log Returns, Z-Score, Skewness, Volume Profile, Velocity/Acceleration.
- Phát hiện tín hiệu `Fake Nuke`, `Real Nuke`, `Bullish Reversal`.
- Dự đoán xác suất tăng/giảm và kỳ vọng EV bằng Random Forest.
- Giao diện dark mode responsive, tích hợp Plotly chart.

## Chạy local
```bash
pip install -r requirements.txt
python app.py
```
Mở `http://localhost:5000` trong trình duyệt.

## Cấu hình AI Gemini

Tạo API key trong [Google AI Studio](https://aistudio.google.com/apikey), sau đó đặt biến môi trường `GEMINI_API_KEY`. Model mặc định là `gemini-2.5-flash`; có thể đổi bằng `GEMINI_MODEL`.

PowerShell:
```powershell
$env:GEMINI_API_KEY = "your-api-key"
$env:GEMINI_MODEL = "gemini-2.5-flash"
python app.py
```

Bash:
```bash
export GEMINI_API_KEY="your-api-key"
export GEMINI_MODEL="gemini-2.5-flash"
python app.py
```

Gemini được ưu tiên. Nếu không cấu hình hoặc Gemini gặp lỗi, ứng dụng thử GitHub Models qua `GITHUB_MODELS_TOKEN` (hoặc `GITHUB_PAT`); nếu provider này cũng không khả dụng, ứng dụng dùng phân tích rule-based. Có thể tham khảo [.env.example](./.env.example) khi cấu hình biến môi trường trên nền tảng deploy. Không commit API key vào Git.

## Cấu hình nguồn dữ liệu chứng khoán

`vnstock` hiện được cài từ kho chính thức Vnstock (PyPI không còn phát hành gói này). Ứng dụng dùng API thế hệ 6; các nguồn cũ `KBS`/`VCI` không còn được tự động chọn. Trên Render, đặt `VNSTOCK_SOURCE` thành nguồn bạn đã đăng ký và cấu hình các biến bí mật tương ứng:

| `VNSTOCK_SOURCE` | Biến môi trường cần có |
| --- | --- |
| `fhsc` | `FHSC_API_KEY` |
| `ssi` | `SSI_API_KEY`, `SSI_API_SECRET` |
| `dnse` | `DNSE_API_KEY`, `DNSE_API_SECRET` |
| `tcbs` | `TCBS_API_KEY` |

Tạo API key trực tiếp tại nhà cung cấp và tự nhập vào Environment của Render; không gửi key qua chat hoặc commit vào repository. Hãy chọn nguồn hỗ trợ cả nến mã cổ phiếu và VN-Index cho nhu cầu của bạn. Chi tiết cài đặt và nguồn có tại [tài liệu Vnstock](https://vnstocks.com/docs/vnstock/v6/cai-dat) và [bảng hỗ trợ dữ liệu](https://vnstocks.com/docs/vnstock/v6/tham-khao/nguon-du-lieu).

Lưu ý: `tcbs` có thể cần mở phiên OTP; nguồn này cần cấu hình phiên phù hợp cho chạy nền trên Render.

## Triển khai lên Web
Ứng dụng đã sẵn sàng cho deployment trên Render, Railway hoặc Heroku.

### Trên Render
1. Tạo repository trên GitHub và đẩy mã nguồn lên.
2. Đăng nhập Render và tạo Web Service mới.
3. Chọn GitHub repository.
4. Command build: `pip install -r requirements.txt` (requirements tự cài vnstock từ kho phát hành chính thức).
5. Start command: `gunicorn app:app`.
6. Trong Environment, đặt `VNSTOCK_SOURCE` và API credentials tương ứng như hướng dẫn ở trên, cùng `GEMINI_API_KEY` nếu bật Gemini.
7. Render sẽ cung cấp URL truy cập.

Render lấy phiên bản Python từ `.python-version`; repository này ghim Python `3.11.9` để tương thích dependencies. `runtime.txt` chỉ được giữ cho nền tảng cần định dạng đó. Nếu service có biến môi trường `PYTHON_VERSION`, biến này ưu tiên hơn `.python-version` và cần đổi về `3.11.9`.

## Làm web trên GitHub
Hiện tại, repo chưa có remote GitHub. Để hoàn tất:

```bash
git init
git add .
git commit -m "Initial commit: Flask stock quant dashboard"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

Sau đó kết nối repository với Render hoặc Railway để có website trực tuyến.

## Lưu ý
- Dữ liệu thực tế phụ thuộc vào API `vnstock`.
- Phần phân tích AI chỉ mang tính thông tin, không phải khuyến nghị đầu tư cá nhân.
