# 🎮 2048 Shin-chan Edition — Deep Q-Learning AI Agent

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Pygame](https://img.shields.io/badge/Pygame-2.5.2-green)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-red?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

An enhanced implementation of the classic **2048** puzzle game featuring custom *Crayon Shin-chan* themed graphics, custom gameplay mechanics, and an autonomous **Deep Reinforcement Learning (DQN) Agent** built with **PyTorch** and **Convolutional Neural Networks (CNNs)**.

> **Academic Context:** Developed as a flagship project for *Introduction to Information Technology* at the **Faculty of Information Technology, VNUHCM - University of Science (HCMUS)**.

---

## 📸 Gameplay & UI Preview

<p align="center">
  <img width="85%" alt="Main Menu" src="https://github.com/user-attachments/assets/980dc1fd-76d3-40bc-b6e1-3fca81f96248" />
  <br>
  <img width="42%" alt="Gameplay Mode" src="https://github.com/user-attachments/assets/ac66a4ed-a746-4224-93f3-3c235e880bb2" />
  <img width="42%" alt="AI Agent Playing" src="https://github.com/user-attachments/assets/46665ec5-941f-48f2-b990-e4d447c1cd5" />
</p>

---

## ✨ Key Features

### 1. Dual Play Modes
- **Human Mode:** Responsive keyboard controls supporting both `Arrow Keys` and `WASD`.
- **Autonomous AI Mode:** Real-time inference powered by a pre-trained CNN-based Deep Q-Network (`AI_model.pth`) capable of navigating standard tiles and dynamic obstacles.

### 2. Custom "Bell Pepper" Obstacle Mechanic
To increase strategic depth beyond standard 2048 rules, the environment introduces a dynamic hazard:
- **Spawn Condition:** Once a `128` tile is reached on the board, newly spawned tiles have a **1% probability** of becoming a **Bell Pepper obstacle** (internal value: `1`) instead of `2` or `4`.
- **Destruction Rule:** Bell Peppers cannot merge with each other. To clear one from the board, the player (or AI) must merge a **`256` tile** directly into the obstacle.
- **AI State Adaptation:** The RL agent encodes obstacles as a distinct state feature (`0.5` normalized weight), enabling the policy network to learn resource accumulation strategies to clear blocked cells.

### 3. System & Quality-of-Life Features
- **State Persistence (Save/Load):** Serialize and restore exact board states, scores, and obstacle positions at any time.
- **Bilingual Localization:** Instant runtime switching between **English** and **Vietnamese**.
- **Audio & Settings:** Granular volume controls and toggles for background music (BGM) and sound effects (SFX).
- **Fault-Tolerant Architecture:** Exception handling across file I/O and game loop states to prevent runtime crashes.

---

## 🧠 AI Architecture & RL Pipeline

The agent interacts with a custom **OpenAI Gym-compatible environment** (`game/core/env_2048.py`) and learns an optimal Q-value policy using **Experience Replay**.

### 1. State Preprocessing (`game/rl/agent_dqn.py`)
Raw $4 \times 4$ board states are transformed before feeding into the neural network:
- **Logarithmic Scaling:** Standard tiles $x \in \{2, 4, 8, \dots\}$ are mapped via $\log_2(x)$ (e.g., $2 \to 1.0$, $4 \to 2.0$) to linearize exponential score growth.
- **Obstacle Encoding:** Empty cells are represented as `0.0`, while Bell Pepper obstacles (`1`) are explicitly encoded as `0.5` so the convolutional filters clearly distinguish hazards from empty space (`0.0`) and `2`-tiles (`1.0`).
- **Feature Normalization:** The entire tensor is scaled by `1/16.0` to stabilize gradient updates during backpropagation.

### 2. Deep Q-Network (`game/rl/dqn_model.py`)
A spatial CNN architecture extracts local adjacency and monotonicity patterns across the $4 \times 4$ grid:

| Layer | Type | Configuration | Output Shape |
| :--- | :--- | :--- | :--- |
| **Input** | Tensor | Reshaped normalized game board | `(1, 4, 4)` |
| **Conv1** | `Conv2d` + `ReLU` | Kernel: `2x2`, Stride: `1`, Filters: `64` | `(64, 3, 3)` |
| **Conv2** | `Conv2d` + `ReLU` | Kernel: `2x2`, Stride: `1`, Filters: `128` | `(128, 2, 2)` |
| **Conv3** | `Conv2d` + `ReLU` | Kernel: `2x2`, Stride: `1`, Filters: `128` | `(128, 1, 1)` |
| **Flatten** | `View` | Flattened spatial feature map | `(128)` |
| **FC1** | `Linear` + `ReLU` | `128` $\to$ `256` hidden units | `(256)` |
| **Output** | `Linear` | `256` $\to$ `4` Q-values (`Up`, `Down`, `Left`, `Right`) | `(4)` |

---

## 🛠️ Installation & Setup

Using **Micromamba** or **Conda** is recommended to isolate dependencies.

### 1. Create & Activate Environment
```bash
micromamba create -n game_2048 python=3.9 -y
micromamba activate game_2048
```

### 2. Clone the Repository
```bash
git clone [https://github.com/trantrunghau22/Game-2048-with-AI.git](https://github.com/trantrunghau22/Game-2048-with-AI.git)
cd Game-2048-with-AI
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Launch the Game
Run the main application (includes both Human Mode and pre-trained AI Mode):
```bash
python main.py
```

### Train the DQN Agent from Scratch
To retrain the reinforcement learning model and save new checkpoints:
```bash
python game/rl/train_dqn.py
```

---

## 📂 Project Structure

```text
Game-2048-with-AI/
├── assets/                  # Media assets (custom Shin-chan sprites, fonts, BGM/SFX)
├── checkpoints/             
│   └── AI_model.pth         # Pre-trained PyTorch weights for the DQN agent
├── game/
│   ├── core/
│   │   ├── env_2048.py      # Core 2048 logic, obstacle mechanics & Gym wrapper
│   │   └── rs.py            # Resource management & path utilities
│   ├── rl/                  # Deep Reinforcement Learning module
│   │   ├── agent_dqn.py     # Epsilon-greedy action selection & state preprocessing
│   │   ├── dqn_model.py     # CNN-based Q-Network architecture
│   │   ├── memory.py        # Experience Replay Buffer
│   │   └── train_dqn.py     # Training loop, target network sync & checkpointing
│   ├── scenes/              # Pygame UI rendering
│   │   ├── intro.py         # Main menu & settings interface
│   │   └── board.py         # Active gameplay board & HUD
│   ├── settings.py          # Global constants, color palettes & screen configs
│   └── app.py               # Main application state machine & game loop
├── bestscore.txt            # Persistent local high-score storage
├── main.py                  # Application entry point
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```
