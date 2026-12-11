# Air-sketch-3d
# ✋ Air Sketch 3D – AI-Powered Hand Gesture Drawing & 3D Model Generation

## 📌 Project Overview

**Air Sketch 3D** is an AI-powered, touchless drawing application that allows users to draw in the air using hand gestures in front of a webcam.

The project uses **Computer Vision, Hand Gesture Recognition, and Generative AI** to convert simple hand-drawn sketches into colorful 3D models.

Users can draw using their index finger, submit their sketches using a fist gesture, and let Google's Gemini AI recognize the drawing and generate a 3D model that appears to float and rotate above their hand.

## 🎯 Objectives

- Enable touchless drawing using hand gestures.
- Detect and track hand movements in real time.
- Convert hand movements into digital sketches.
- Recognize sketches using Gemini AI.
- Generate interactive-looking 3D models from recognized sketches.
- Create an innovative human-computer interaction experience.

## 🚀 Key Features

1. **Real-Time Hand Tracking:** Detects hand landmarks using MediaPipe.
2. **Air Drawing:** Draw on the screen by moving your index finger.
3. **Gesture Recognition:** Identifies drawing, pen-up, and fist gestures.
4. **AI Sketch Recognition:** Uses Google Gemini AI to understand the drawing.
5. **3D Model Generation:** Creates 3D objects using basic geometric shapes.
6. **3D Animation:** Displays rotating 3D models above the detected hand.
7. **AI-Generated Speech Text:** Generates a short character-style message displayed in a speech bubble.
8. **Undo and Clear:** Allows users to undo their last stroke or clear the entire drawing.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam access and image processing |
| MediaPipe | Hand detection and tracking |
| NumPy | Mathematical operations and 3D calculations |
| Google Gemini AI | Sketch recognition and 3D model design |
| JSON | Structured AI-generated model data |
| Threading | Background AI processing |

## 👆 Hand Gesture Controls

| Hand Gesture | Action |
|---|---|
| Index Finger Up | Draw in the air |
| Open Palm | Stop drawing (Pen Up) |
| Closed Fist (1 second) | Submit sketch to Gemini AI |
| C Key | Clear the drawing |
| U Key | Undo the last stroke |
| Q Key | Exit the application |

## ⚙️ How It Works

**Step 1: Webcam Initialization**

The application accesses the webcam using OpenCV and captures live video.

**Step 2: Hand Detection**

MediaPipe detects the hand and identifies 21 hand landmarks.

**Step 3: Gesture Recognition**

The system identifies the user's hand gesture and determines whether to draw, stop drawing, or submit the sketch.

**Step 4: Air Drawing**

When the index finger is raised, its movement is tracked and converted into digital drawing strokes.

**Step 5: AI Sketch Recognition**

When the user holds a fist for one second, the completed sketch is sent to Google Gemini AI.

**Step 6: 3D Model Generation**

Gemini identifies the drawing and returns structured JSON containing the object name, shapes, positions, sizes, rotations, and colors.

**Step 7: 3D Model Rendering**

Python, NumPy, and OpenCV process the generated geometric shapes and render a rotating 3D model above the user's hand.

## 📦 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Open the Project Folder

```bash
cd Air-Sketch-3D
```

### 3. Install Required Libraries

```bash
pip install opencv-python numpy mediapipe google-genai
```

### 4. Configure Gemini API Key

Create a Gemini API key through Google AI Studio.

Set the API key as an environment variable.

For Windows CMD:

```cmd
set GEMINI_API_KEY=YOUR_API_KEY
```

For PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```

The application should read the key using:

```python
api_key = os.environ["GEMINI_API_KEY"]
```

**Security:** Never upload your API key to GitHub. Keep it private and use environment variables.

### 5. Run the Application

```bash
python "air_sketch 3D.py"
```

Make sure your webcam is connected and accessible.

## 📁 Project Structure

```text
Air-Sketch-3D/
│
├── air_sketch 3D.py
├── README.md
├── requirements.txt
└── .gitignore
```

## 💡 Example Applications

- Touchless digital drawing.
- Interactive educational demonstrations.
- AI-powered creative applications.
- Human-computer interaction.
- Computer vision and gesture-based interfaces.
- 3D visualization and creative design.

## 🔮 Future Enhancements

- Add more hand gestures and drawing tools.
- Support multiple hand tracking.
- Improve sketch recognition accuracy.
- Add more detailed 3D models.
- Introduce voice-based interaction.
- Allow users to save and export generated 3D models.
- Develop a web-based version of the application.

## 👩‍💻 Author

**Vrushti Desai**

B.Sc. Data Science Student

## ⭐ Conclusion

Air Sketch 3D demonstrates how Computer Vision, Artificial Intelligence, and 3D rendering can work together to create an interactive drawing experience.

It transforms simple hand movements into digital sketches and uses Generative AI to turn those sketches into animated 3D visualizations.

**Draw in the Air. Let AI Bring Your Imagination to Life!**
