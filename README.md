# 🧙‍♂️ Real-Time Invisibility Cloak & Portal (AR Project)

An Augmented Reality (AR) application that creates an "Invisibility Cloak" or a "Sci-Fi Portal" effect in real-time using **YOLOv8 Instance Segmentation** and **OpenCV**.

This project processes the live video feed to detect specific objects (e.g., a person, a cup, or a phone) and replaces them dynamically with either the background or a custom texture.

## 🌟 Features

* **Dual Modes:**
    * 👻 **Invisibility Mode:** Replaces the object with the pre-captured background (Harry Potter style).
    * 🌌 **Portal Mode:** Replaces the object with a custom texture (e.g., Space, Matrix code).
* **Dynamic Object Selection:** Switch targets instantly (e.g., hide a cup, then hide a person) using the COCO dataset IDs.
* **Live Tuning:** Built-in trackbars to adjust Erosion, Dilation, and Blur parameters in real-time for the perfect blend.
* **Smart Edge Handling:** Uses morphological operations and padding to ensure clean edges without artifacts.

## 🛠️ Tech Stack

* **Python 3.x**
* **OpenCV:** For image processing and morphological operations.
* **Ultralytics YOLOv8:** For state-of-the-art instance segmentation.
* **NumPy:** For matrix manipulations.

## 📦 Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/ervalcn/RealTime-Invisibility-Cloak.git
    cd RealTime-Invisibility-Cloak
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  (Optional) Add a custom image named `texture.jpg` to the project folder for Portal Mode.

## 🚀 Usage

Run the main script:
```bash
python Invisibility.py

Key,Action
b,Capture Background: Step out of the frame and press this first.
1,Invisibility Mode: Selects the standard cloak mode.
2,Portal Mode: Selects the texture overlay mode.
s,"Change Target: Enter a new ID in the terminal (e.g., 0 for Person, 67 for Phone)."
m,Menu: Return to the mode selection screen.
q,Quit: Exit the application.

⚙️ How It Works
Background Subtraction: The app captures a static frame of the background.

Segmentation: YOLOv8-Seg detects the object and generates a pixel-perfect mask.

Refinement: The mask undergoes morphological operations (Erosion/Dilation) and Gaussian Blur to smooth the edges.

Blending: Using Alpha Blending, the object's pixels are replaced with the background or texture pixels seamlessly.

Developed by [Erva Alacan]