import os
import cv2
import numpy as np
import tensorflow as tf
from transformers import pipeline
from PIL import Image
from collections import Counter

IMG_SIZE = 224
NUM_CHANNELS = 3

def preprocess_frame(frame):
    #Preprocess frame for model input
    try:
        if frame is None or frame.size == 0:
            return None

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB

        resized = cv2.resize(rgb_frame, (IMG_SIZE, IMG_SIZE))  # Resize

        normalized = resized.astype('float32') / 255.0  # Normalize pixel values to [0, 1]

        processed = np.expand_dims(normalized, axis=0)  # Add batch dimension
        return processed
    except Exception as e:
        # print(f"Error preprocessing frame: {e}") # Suppressed for cleaner output
        return None

def test_video(video_path):
    print("\nLoading emotion detection model...")
    try:
        # Load the emotion detection model using transformers
        model = pipeline("image-classification", model="Dewa/dog_emotion_v2")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    cap = cv2.VideoCapture(video_path)  # Open video file
    if not cap.isOpened():
        print(f"Error: Could not open video file at {video_path}")
        return

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30 # Default to 30 FPS if not readable
        print(f"Warning: Could not read video FPS. Assuming {fps} fps.")

    # Calculate frames to skip for approximately 0.5 second intervals
    frames_to_skip = max(1, int(fps * 0.5))

    frame_count = 0
    processed_count = 0
    emotions = []
    confidences = []
    print(f"\nProcessing video at intervals of ~0.5s ({frames_to_skip} frames)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # 1. Frame Skipping
        if frame_count % frames_to_skip != 0:
            continue

        # 2. **CRITICAL FIX: Preprocessing must happen for every frame that is NOT skipped.**
        processed_frame = preprocess_frame(frame)

        if processed_frame is None:
            continue

        # 3. Progress Tracking
        processed_count += 1
        if processed_count % 10 == 0: # Print progress every 10 processed frames
            print(f"Processed {processed_count} frames")

        # Convert processed frame to PIL image
        pil_image = Image.fromarray((processed_frame[0] * 255).astype(np.uint8))

        # Get predictions using the pipeline
        predictions = model(pil_image)

        if predictions: # Ensure predictions list is not empty
            emotions.append(predictions[0]['label'])
            confidences.append(predictions[0]['score'])

    # Clean up
    cap.release()

    # Calculate overall results
    if emotions:
        most_common_emotion, count = Counter(emotions).most_common(1)[0]
        average_confidence = sum(confidences) / len(confidences)
        print(f"\nProcessing complete!")
        print(f"Total frames in video: {frame_count}")
        print(f"Frames processed: {processed_count}")
        print(f"Overall emotion: **{most_common_emotion}**")
        print(f"Average confidence: {average_confidence:.2f}")
    else:
        print("\nNo frames were processed successfully")

if __name__ == "__main__":

    # The hardcoded path below is commented out to allow for user input as originally intended.
    # If using the hardcoded path, ensure it is correct and accessible (e.g., 'C:/videos/video.mp4')
    # video_path = 'm:/India/Sem5/DSIP/Reaserch Paper+Project/Project/video.mp4'

    # case 1
    # video_path = '/content/Dog1.mp4' # happy

    # case 2
    # video_path = '/content/Dog2.mp4' # Angry

    # case 3
    video_path = '/content/Dog3.mp4' # Happy

    test_video(video_path)