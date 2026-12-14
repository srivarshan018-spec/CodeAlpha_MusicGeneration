import customtkinter as ctk
import subprocess
import threading
import sys
import os
import shutil
import winsound

from pathlib import Path
from tkinter import messagebox, filedialog

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class MelodyAI(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Melody AI 1.0")
        self.geometry("1000x750")
        self.minsize(850, 700)
        self.configure(fg_color="#0B1120")

        self.create_ui()

    def create_ui(self):

        # Header

        ctk.CTkLabel(
            self,
            text="MELODY AI",
            font=("Segoe UI", 44, "bold"),
            text_color="#60A5FA"
        ).pack(pady=(25, 0))

        ctk.CTkLabel(
            self,
            text="Intelligent AI Music Generation Studio",
            font=("Segoe UI", 18),
            text_color="#94A3B8"
        ).pack(pady=5)

        ctk.CTkLabel(
            self,
            text="PYTORCH  |  LSTM  |  OFFLINE AI",
            font=("Segoe UI", 12, "bold"),
            text_color="#34D399"
        ).pack(pady=8)

        # Configuration panel

        card = ctk.CTkFrame(
            self,
            corner_radius=20,
            fg_color="#162033"
        )
        card.pack(padx=60, pady=15, fill="x")

        ctk.CTkLabel(
            card,
            text="Music Configuration",
            font=("Segoe UI", 23, "bold")
        ).pack(pady=15)

        # Music length

        self.length_label = ctk.CTkLabel(
            card,
            text="Music Length: 100 tokens",
            font=("Segoe UI", 16)
        )
        self.length_label.pack()

        self.length = ctk.CTkSlider(
            card,
            from_=50,
            to=500,
            number_of_steps=450,
            command=lambda v:
            self.length_label.configure(
                text=f"Music Length: {int(v)} tokens"
            )
        )
        self.length.set(100)
        self.length.pack(
            padx=50, pady=10, fill="x"
        )

        # Creativity

        self.creativity_label = ctk.CTkLabel(
            card,
            text="Creativity: 0.9",
            font=("Segoe UI", 16)
        )
        self.creativity_label.pack()

        self.creativity = ctk.CTkSlider(
            card,
            from_=0.2,
            to=2.0,
            number_of_steps=18,
            command=lambda v:
            self.creativity_label.configure(
                text=f"Creativity: {v:.1f}"
            )
        )
        self.creativity.set(0.9)
        self.creativity.pack(
            padx=50, pady=10, fill="x"
        )

        # Music speed

        self.bpm_label = ctk.CTkLabel(
            card,
            text="Music Speed: 90 BPM",
            font=("Segoe UI", 16)
        )
        self.bpm_label.pack()

        self.bpm = ctk.CTkSlider(
            card,
            from_=40,
            to=180,
            number_of_steps=140,
            command=lambda v:
            self.bpm_label.configure(
                text=f"Music Speed: {int(v)} BPM"
            )
        )
        self.bpm.set(90)
        self.bpm.pack(
            padx=50, pady=(10, 20), fill="x"
        )

        # Generate button

        self.generate_button = ctk.CTkButton(
            self,
            text="Generate AI Music",
            height=50,
            font=("Segoe UI", 19, "bold"),
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self.start_generation
        )
        self.generate_button.pack(
            padx=60, pady=10, fill="x"
        )

        # Progress bar

        self.progress = ctk.CTkProgressBar(
            self,
            mode="indeterminate",
            progress_color="#60A5FA"
        )
        self.progress.pack(
            padx=60, pady=8, fill="x"
        )
        self.progress.set(0)

        self.status = ctk.CTkLabel(
            self,
            text="Ready to generate music",
            font=("Segoe UI", 14),
            text_color="#94A3B8"
        )
        self.status.pack(pady=5)

        # Music controls

        controls = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        controls.pack(pady=10)

        self.play_button = ctk.CTkButton(
            controls,
            text="Play Music",
            width=140,
            height=40,
            fg_color="#16A34A",
            command=self.play_music
        )
        self.play_button.grid(
            row=0, column=0, padx=5
        )

        ctk.CTkButton(
            controls,
            text="Stop",
            width=100,
            height=40,
            fg_color="#DC2626",
            command=self.stop_music
        ).grid(row=0, column=1, padx=5)

        self.wav_button = ctk.CTkButton(
            controls,
            text="Save WAV",
            width=140,
            height=40,
            command=lambda: self.save_file("wav")
        )
        self.wav_button.grid(
            row=0, column=2, padx=5
        )

        self.midi_button = ctk.CTkButton(
            controls,
            text="Save MIDI",
            width=140,
            height=40,
            command=lambda: self.save_file("mid")
        )
        self.midi_button.grid(
            row=0, column=3, padx=5
        )

        ctk.CTkButton(
            self,
            text="Open Output Folder",
            width=220,
            command=self.open_folder
        ).pack(pady=5)

        ctk.CTkLabel(
            self,
            text="Developed by K V Srivarshan",
            font=("Segoe UI", 13, "bold"),
            text_color="#94A3B8"
        ).pack(pady=(12, 0))

        ctk.CTkLabel(
            self,
            text="CodeAlpha | Artificial Intelligence Internship",
            text_color="#64748B"
        ).pack()

    def start_generation(self):

        if not (BASE / "checkpoints/model.pt").exists():

            messagebox.showerror(
                "Model Missing",
                "Train the model using train.py first."
            )
            return

        self.stop_music()

        length = int(self.length.get())
        temperature = round(self.creativity.get(), 1)
        bpm = int(self.bpm.get())

        self.generate_button.configure(
            state="disabled"
        )

        for button in (
            self.play_button,
            self.wav_button,
            self.midi_button
        ):
            button.configure(state="disabled")

        self.progress.start()

        self.status.configure(
            text="AI is composing your music...",
            text_color="#60A5FA"
        )

        threading.Thread(
            target=self.generate_music,
            args=(length, temperature, bpm),
            daemon=True
        ).start()

    def generate_music(self, length, temperature, bpm):

        try:

            result = subprocess.run(
                [
                    sys.executable,
                    str(BASE / "generate.py"),
                    "--length", str(length),
                    "--temperature", str(temperature),
                    "--bpm", str(bpm)
                ],
                cwd=str(BASE),
                capture_output=True,
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW
            )

            if result.returncode != 0:
                raise RuntimeError(
                    result.stderr or result.stdout
                )

            if not all(
                (OUTPUT / name).exists()
                for name in (
                    "generated.mid",
                    "generated.wav"
                )
            ):
                raise RuntimeError(
                    "Generated output files are missing."
                )

            self.after(0, self.generation_success)

        except Exception as e:

            error = str(e)

            self.after(
                0,
                lambda msg=error:
                self.generation_error(msg)
            )

    def reset_controls(self):

        self.progress.stop()

        self.generate_button.configure(
            state="normal"
        )

        for button in (
            self.play_button,
            self.wav_button,
            self.midi_button
        ):
            button.configure(state="normal")

    def generation_success(self):

        self.reset_controls()
        self.progress.set(1)

        self.status.configure(
            text="Music generated successfully!",
            text_color="#22C55E"
        )

    def generation_error(self, error):

        self.reset_controls()
        self.progress.set(0)

        self.status.configure(
            text="Music generation failed",
            text_color="#EF4444"
        )

        messagebox.showerror("Error", error)

    def play_music(self):

        path = OUTPUT / "generated.wav"

        if not path.exists():

            messagebox.showwarning(
                "No Music",
                "Generate music first."
            )
            return

        try:

            winsound.PlaySound(
                str(path),
                winsound.SND_FILENAME |
                winsound.SND_ASYNC |
                winsound.SND_NODEFAULT
            )

            self.status.configure(
                text="Playing AI-generated music",
                text_color="#22C55E"
            )

        except RuntimeError as e:
            messagebox.showerror("Playback Error", str(e))

    def stop_music(self):

        winsound.PlaySound(None, 0)

        self.status.configure(
            text="Music stopped",
            text_color="#94A3B8"
        )

    def save_file(self, extension):

        source = OUTPUT / f"generated.{extension}"

        if not source.exists():

            messagebox.showwarning(
                "No Music",
                "Generate music first."
            )
            return

        destination = filedialog.asksaveasfilename(
            defaultextension=f".{extension}",
            initialfile=f"melody_ai.{extension}",
            filetypes=[
                (
                    extension.upper() + " File",
                    f"*.{extension}"
                )
            ]
        )

        if destination:

            try:

                if source.resolve() != Path(destination).resolve():
                    shutil.copyfile(source, destination)

                messagebox.showinfo(
                    "Success",
                    "Music saved successfully!"
                )

            except OSError as e:
                messagebox.showerror("Save Error", str(e))

    def open_folder(self):

        OUTPUT.mkdir(exist_ok=True)
        os.startfile(str(OUTPUT))


if __name__ == "__main__":

    app = MelodyAI()
    app.mainloop()