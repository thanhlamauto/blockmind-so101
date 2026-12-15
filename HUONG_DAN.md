# Chạy trên SO-ARM thật

> Phần này mới được kiểm thử với robot giả lập, **chưa chạy trên tay máy thật**. Làm đúng thứ tự, luôn để một tay ở công tắc nguồn và dừng ngay khi có gì lạ.

## 1. Cài đặt

Dùng chung môi trường LeRobot 0.7.1 đang có:

```bash
git clone https://github.com/thanhlamauto/blockmind-so101 ~/Projects/blockmind-so101
cd ~/Projects/blockmind-so101
pip install -r requirements.txt
python scripts/setup_robot.py --camera 0
```

`setup_robot.py` chỉ đọc motor, không làm tay máy chuyển động. Nó tự tìm tay follower (kể cả khi cắm cùng tay leader) và ghi `robot.json`. `--camera` là số thứ tự của camera cổ tay.

Nếu nó không tìm ra, tự điền `port` và `id` trong `robot.json` theo mẫu `robot.example.json`.

### Đồ vật để xếp

**Thanh rút gỗ nhiều màu** (khuyên dùng): đo một thanh, rồi đặt kích thước **một lần cho mỗi cửa sổ Terminal**, theo thứ tự dài, rộng, cao (mm):

```bash
export BLOCK_MM=75,25,15
```

Dùng mỗi màu một thanh: `red`, `green`, `yellow`, `sky` (xanh da trời). Đặt nằm, mặt to úp xuống bàn, cách nhau ít nhất 9 cm, trong vòng cung cách đế 13–22 cm. Bàn màu trơn, không trùng màu gỗ.

**Khối lập phương**: 25 mm thì không cần đặt gì; cỡ khác dùng `export CUBE_MM=22`. Trên 25 mm chỉ xếp được 2 tầng. Không có khối thì in: `python scripts/print_cubes.py`.

## 2. Kiểm tra từng bước

Cách gọn nhất: `bash robot.sh setup`, rồi lần lượt `bash robot.sh 1`, `2`, `3`, `calibrate`, `4`, `5`, `6`, `stack`. Script tự đặt kích thước thanh gỗ 75 x 25 x 14,8 mm và ghi mọi thứ in ra vào `results/robot_log.txt`.

Thêm `--fake` để tập trước với robot giả lập.

| Lệnh | Phải thấy |
|---|---|
| `python scripts/real_check.py 1` | Motor thả lỏng. Đầu kẹp chạm bàn cách đế 20 cm: x ≈ 0.20, y ≈ 0, z ≈ 0.01. Đưa sang trái của tay máy thì y tăng |
| `python scripts/real_check.py 2` | Từng khớp nhích 5 độ, số đo khớp số yêu cầu trong khoảng 2 độ |
| `python scripts/real_check.py 3` | Về tư thế di chuyển, không chạm gì |
| `python scripts/calibrate_wrist_camera.py --print-board` | In `board.pdf` ở tỉ lệ 100%, mỗi ô 18 mm. Không có máy in: mở toàn màn hình trên iPad đặt nằm trên bàn |
| `python scripts/calibrate_wrist_camera.py` | Sai số dưới 1.5 px, kết quả tự ghi vào `robot.json`. Dùng iPad thì thêm `--square-mm` (đo bằng thước) và `--thickness` (bề dày iPad, tính bằng mét) |
| `python scripts/real_check.py 4 --xy 0.20 0.00` | Đầu kẹp dừng trên đúng điểm bạn đo bằng thước, lệch dưới 5 mm |
| `python scripts/real_check.py 5 --cubes red,green,yellow,sky` | Viền trắng trong `results/look/*.jpg` ôm sát từng thanh |
| `python scripts/real_check.py 6 --cubes red` | Gắp và đặt được một khối |

Nếu bước 1 sai chiều ở khớp nào, đặt `"sign": {"tên_khớp": -1}` trong `robot.json`. Nếu bước 5 không thấy thanh nào đó: `python scripts/tune_colors.py results/look/raw3.png --at red:310,200` (điểm ảnh nằm trong thanh), rồi chép dòng `"hsv"` nó in ra vào `robot.json`.

## 3. Xếp tháp

```bash
python scripts/run_task.py --real --goal sky,yellow,green,red           # chỉ in kế hoạch
python scripts/run_task.py --real --live --goal sky,yellow,green,red    # tay máy chuyển động
```

## 4. Tự thu dữ liệu, không cần tay leader

```bash
python scripts/record_demos.py --episodes 50
```

Tay máy tự xếp khối đỏ lên khối xanh, kiểm tra bằng camera, chỉ lưu lượt thành công, rồi tự dỡ ra cho lượt sau. Script dừng nếu ổ ngoài chưa cắm. Không tải gì lên mạng.

## 5. Huấn luyện

```bash
lerobot-train --dataset.repo_id=local/so101 --dataset.root=/Volumes/.../so101_red_on_blue_... \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --trackio.push_to_hub=false --output_dir=outputs/act
```

Thay `--policy.type=act` bằng `--policy.path=lerobot/smolvla_base` để fine-tune SmolVLA. Trackio mặc định đẩy log lên Hugging Face, nên giữ `--trackio.push_to_hub=false` nếu muốn giữ riêng.

**Chỗ gắn LinCache:** `denoise_step` trong vòng `euler_integrate` của `lerobot/policies/smolvla/modeling_smolvla.py`. Bản thử nhỏ nằm ở `Policy.chunk` trong `so101_blocks/learning/flow.py`.
