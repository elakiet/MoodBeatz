MoodBeatz is an intelligent music recommendation system that personalizes song suggestions based on a user’s real-time emotional state. By leveraging facial expression analysis and deep learning techniques, the system detects emotions and recommends music that aligns with the user’s mood, creating a more engaging and personalized listening experience.

Features
- Real-time facial emotion detection
- Deep learning-based emotion classification (CNN)
- Supports multiple emotions (happy, sad, angry, neutral, etc.)
- Personalized music recommendations
- Interactive web interface (Flask / Streamlit)
- Integration with YouTube API for dynamic song retrieval
- Fast and responsive system
  
How It Works
  The system captures real-time video input using a webcam.
  Facial landmarks are detected using MediaPipe.
  Extracted features are processed and passed into a CNN model built with TensorFlow/Keras.
  The model classifies the user’s emotional state.
  Based on the detected emotion and user preferences (language and singer), music is recommended.
  The system retrieves relevant songs using the YouTube API and displays them through a web interface.

Tech Stack
  Frontend: HTML, CSS, JavaScript
  Backend: Flask / Streamlit
  Machine Learning: TensorFlow, Keras
  Computer Vision: MediaPipe, OpenCV
  API Integration: YouTube Data API

Model Details
  Model Type: Convolutional Neural Network (CNN)
  Input: Facial landmark features (468 key points)
  Output: Emotion classification
  Training: Custom dataset created using MediaPipe
  Epochs: 50
  Performance: High accuracy in real-time emotion prediction

Dataset
A custom dataset was created by capturing facial expressions using MediaPipe. Facial landmarks were extracted and labeled with corresponding emotions. This dataset was used to train the deep learning model for accurate emotion classification.

Future Enhancements
- Develop a mobile application version
- In-app music player (no external redirection)
- Integration with Spotify or other music streaming platforms
- Multimodal emotion detection (voice + facial expressions)
- Adaptive learning based on user feedback
- Cloud deployment for scalability
- Applications
    Personalized music streaming
    Mood-based entertainment systems
    Mental wellness and stress management
    Human-computer interaction systems

Conclusion
MoodBeatz demonstrates how affective computing and machine learning can be combined to enhance music recommendation systems. By incorporating real-time emotion detection, the system provides a more intuitive, adaptive, and personalized user experience compared to traditional recommendation approaches.
