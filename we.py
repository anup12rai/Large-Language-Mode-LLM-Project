
import requests
import pygame
import io
import time

# JARVIC TTS SERVER
TTS_URL = "https://jarvic-tts.onrender.com/api/tts"

# Initialize audio player
pygame.mixer.init()

def speak(text):
    try:
        print("JARVIC:", text)

        # Send text to your Render TTS server
        response = requests.get(
            TTS_URL,
            params={"text": text},
            timeout=120
        )

        response.raise_for_status()

        # Check whether the server returned audio
        content_type = response.headers.get("Content-Type", "")

        if "audio" not in content_type and "octet-stream" not in content_type:
            print("TTS Server Error:", response.text[:500])
            return

        # Play generated audio
        audio_data = io.BytesIO(response.content)

        pygame.mixer.music.load(audio_data)
        pygame.mixer.music.play()

        # Wait until speech finishes
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)

    except requests.exceptions.RequestException as e:
        print("Connection Error:", e)

    except Exception as e:
        print("TTS Error:", e)


# TEST JARVIC
if __name__ == "__main__":

    speak("Hello! I am JARVIC, your AI assistant.")

    speak("Your text to speech system is working.")

    speak("Welcome back!")

    while True:
        text = input("\nEnter text (or type exit): ")

        if text.lower() == "exit":
            print("JARVIC stopped.")
            break

        if text.strip():
            speak(text)
