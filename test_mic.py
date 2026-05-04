import speech_recognition as sr

r = sr.Recognizer()
with sr.Microphone() as src:
    print("Calibrating ambient noise (be quiet for 1 sec)...")
    r.adjust_for_ambient_noise(src, duration=1)
    print(f"Energy threshold: {r.energy_threshold}")
    print("Now say SHOOT loudly...")
    audio = r.listen(src, timeout=5, phrase_time_limit=3)
    print(f"Got {len(audio.frame_data)} bytes of audio")
    try:
        text = r.recognize_google(audio)
        print("Heard:", repr(text))
    except sr.UnknownValueError:
        print("Google could not understand")
    except sr.RequestError as e:
        print("API error:", e)
