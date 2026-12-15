<div align="center">

<img src="media/banner.svg" width="100%" alt="BlockMind: block stacking with the SO-101 robot arm">

<br>

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-physics-0B5FFF?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20only-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![LeRobot](https://img.shields.io/badge/🤗%20LeRobot-0.7.1-FFD21E?style=for-the-badge)
![License](https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=for-the-badge)

### Take its cube away. It notices, replans, and finishes the tower.

<img src="media/agent.gif" width="100%" alt="The arm builds a tower; someone takes a cube away; the arm replans and finishes">

<img src="media/stats.svg" width="100%" alt="Key results">

<sub>All numbers are measured in simulation. Real-arm experiments are next.</sub>

</div>

## 🧠 How it thinks

```mermaid
flowchart LR
    A["👁️ Look<br/>wrist camera"] --> B["🗺️ Belief<br/>towers + poses"]
    B --> C["🧩 CSP<br/>free slots"]
    C --> D["⭐ A*<br/>cheapest plan"]
    D --> E["🦾 Act<br/>one move"]
    E -- after every move --> A
```

## 🪵 New blocks, same brain

<div align="center"><img src="media/bars.gif" width="60%"><br>Wooden bars, four high. Someone moves one: <b>49/50</b> finished anyway.</div>

## 🎓 Then it learns

<table>
<tr>
<td width="50%" align="center"><img src="media/clone.gif" width="100%"><br><b>Imitation</b><br>50 demos, rotated: <b>91%</b> on new scenes</td>
<td width="50%" align="center"><img src="media/lift.gif" width="100%"><br><b>Reinforcement learning</b><br>zero demos: <b>200/200</b> lifts</td>
</tr>
</table>

## 📊 Results

<img src="results/figures.png" width="100%" alt="Six result plots">

## ⚡ Try it

```bash
pip install -r requirements.txt
python scripts/run_task.py --goal blue,green,red --disturb --video out.mp4
```

📄 [Report](report/report.pdf) · 🎤 [Slides](slides/slides.pdf) · 🦾 [Run it on a real SO-101 (tiếng Việt)](HUONG_DAN.md)

## 👥 Team

Nguyễn Thanh Lâm · Kiều Sơn Tùng · Phạm Chí Bằng · Lê Anh Minh · Nguyễn Tất Hưng

<sub>IT3160E Introduction to Artificial Intelligence, Hanoi University of Science and Technology. Arm model from <a href="https://github.com/TheRobotStudio/SO-ARM100">SO-ARM100</a> (Apache 2.0).</sub>
