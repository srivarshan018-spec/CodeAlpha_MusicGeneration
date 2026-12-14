# 🎵 Melody AI 1.0

### Intelligent AI Music Generation Studio

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-orange?logo=pytorch)
![AI](https://img.shields.io/badge/AI-LSTM-purple)
![GUI](https://img.shields.io/badge/GUI-CustomTkinter-green)
![Platform](https://img.shields.io/badge/Platform-Windows-blue?logo=windows)
![Internship](https://img.shields.io/badge/Internship-CodeAlpha-red)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## 📖 About the Project

Melody AI 1.0 is an intelligent music generation
application developed as part of the CodeAlpha
Artificial Intelligence Internship.

The system uses a Long Short-Term Memory (LSTM)
neural network to learn musical patterns from
classical music data and generate new musical
sequences.

The application provides a modern graphical
interface that allows users to generate, play,
customize and export AI-generated music.

## ✨ Key Features

- 🎵 AI-powered music generation
- 🧠 LSTM deep learning model
- 🎹 Classical music dataset preprocessing
- 🎚️ Adjustable music length
- 💡 Adjustable AI creativity
- ⏱️ Custom music speed (BPM)
- ▶️ Built-in audio playback
- ⏹️ Music stop control
- 💾 MIDI and WAV file export
- 📂 Quick access to output folder
- 🌙 Modern dark-themed interface
- 🔒 Offline music generation after training

## 📸 Application Screenshots

### 1. Home Interface

![Home Interface](interface.webp)

### 2. Successful Music Generation

![Music Generation](generation.webp)

### 3. AI Music Playback

![Music Playback](playback.webp)

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming language |
| PyTorch | Deep learning framework |
| LSTM | Musical sequence learning |
| Music21 | Music data preprocessing |
| NumPy | Numerical operations |
| CustomTkinter | Graphical user interface |
| WinSound | WAV audio playback |
| MIDI | Musical sequence export |

## 🧠 System Architecture

```text
Classical Music Dataset
          ↓
Data Preprocessing
          ↓
Musical Token Sequences
          ↓
LSTM Neural Network
          ↓
Model Training
          ↓
AI Music Generation
          ↓
MIDI and WAV Conversion
          ↓
GUI Playback and Export
```

## 📊 Model Training Results

The LSTM model was successfully trained for
5 epochs using CPU-based training.

- Vocabulary size: 221
- Sequence windows: 2383
- Training device: CPU
- Training epochs: 5

| Epoch | Training Loss | Validation Loss |
|-------|---------------|-----------------|
| 1 | 3.858 | 3.295 |
| 2 | 2.897 | 2.914 |
| 3 | 2.477 | 2.691 |
| 4 | 2.178 | 2.588 |
| 5 | 1.932 | 2.570 |

Both training and validation losses decreased
during training, indicating that the model
learned patterns from the musical dataset.

## ⚙️ Music Configuration

| Parameter | Range | Default |
|-----------|-------|---------|
| Music Length | 50–500 tokens | 100 |
| Creativity | 0.2–2.0 | 0.9 |
| Music Speed | 40–180 BPM | 90 BPM |

## 🚀 Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/srivarshan018-spec/CodeAlpha_MusicGeneration.git
```

### Step 2: Open the Project Folder

```bash
cd CodeAlpha_MusicGeneration
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Preprocess the Dataset

```bash
python preprocess.py
```

### Step 5: Train the AI Model

```bash
python train.py --epochs 5
```

### Step 6: Launch Melody AI

```bash
python app.py
```

## 🎼 Generate Music Without GUI

```bash
python generate.py --length 100
```

## 📂 Project Structure

```text
CodeAlpha_MusicGeneration/
│
├── app.py
├── generate.py
├── model.py
├── preprocess.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── interface.webp
├── generation.webp
├── playback.webp
│
├── generated.mid
└── generated.wav
```

The checkpoints and output directories are
created during training and generation.

## 🎧 Sample AI-Generated Music

- [Download MIDI Music](generated.mid)
- [Download WAV Music](generated.wav)

## 🔮 Future Enhancements

- Multiple music genres
- Instrument selection
- Music waveform visualization
- MP3 audio export
- Real-time music generation
- Advanced deep learning architectures
- Cross-platform audio playback

## 🎓 Internship Details

| Details | Information |
|---------|-------------|
| Organization | CodeAlpha |
| Domain | Artificial Intelligence |
| Task | Task 3 |
| Project | Music Generation with AI |
| Status | Completed |

## 👨‍💻 Developer

**K V Srivarshan**

Information Technology

St. Joseph's College of Engineering, Chennai

[GitHub Profile](https://github.com/srivarshan018-spec)

---

⭐ If you like this project, consider giving
this repository a star!

### Developed with Python and Artificial Intelligence
