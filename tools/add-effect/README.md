# Add Effect

Công cụ thử hiệu ứng khuôn mặt độc lập. Bản Linux x86_64 trong GitHub Actions có sẵn ONNX Runtime và YuNet. Giải nén rồi chạy `./add-effect-test`. Cài FFmpeg nếu cần mở video.

Chọn ảnh hoặc tải một khung video. Kéo trong vùng hiệu ứng để chỉnh vị trí riêng cho từng khuôn mặt. Các lớp trên cùng một mặt di chuyển cùng nhau. Bấm **Đặt lại mặt** để khôi phục mặt đang chọn hoặc **Đặt lại vị trí** để khôi phục tất cả. Thay file, tải khung hình mới, đổi nhóm mặt hoặc quét lại sẽ xóa các độ lệch. Khi xuất video, độ lệch đi theo quỹ đạo đã khớp ở khung đang xem. Một quỹ đạo mới sau khi cắt cảnh sẽ dùng vị trí tự động.

Bấm nền để ẩn khung và điểm mốc trước khi xuất. Space phát thử hiệu ứng trên ảnh tĩnh. Mục Effects tự lưu danh sách hiệu ứng, không lưu vị trí của người trong ảnh vào preset.

Để phát triển riêng, dùng `cargo build --locked` trong thư mục này. Đặt model theo thông tin trong `src/face_mosaic/model.rs` hoặc đặt biến `YUNET_MODEL` tới file ONNX. Thư mục này có workspace riêng và không cần build editor Concat.
