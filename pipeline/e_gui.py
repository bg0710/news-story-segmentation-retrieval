"""Stage E: Tkinter browser for the indexed stories.

Shows every story's title, thumbnail and summary; the search box keeps
stories whose keywords, summary or filename contain any of the typed words.
"Play" opens the clip in the system's default player.

Usage:
    python e_gui.py out/library
"""
import os
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox

import pandas as pd
from PIL import Image, ImageTk


def open_file(path):
    if sys.platform == "darwin":
        subprocess.run(["open", path], check=True)
    elif sys.platform.startswith("win"):
        os.startfile(path)  # noqa: S606
    else:
        subprocess.run(["xdg-open", path], check=True)


class NewsUI:
    def __init__(self, master, folder):
        self.folder = folder
        self.index = pd.read_csv(os.path.join(folder, "news_index.csv")).fillna("")
        master.title("News Story Browser")
        master.geometry("800x600")

        self.search_var = tk.StringVar()
        bar = tk.Frame(master)
        bar.pack(fill="x", padx=10, pady=5)
        tk.Label(bar, text="Search:").pack(side="left")
        entry = tk.Entry(bar, textvariable=self.search_var)
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", self.update_view)
        tk.Button(bar, text="Search", command=self.update_view).pack(side="left", padx=5)
        tk.Button(bar, text="Clear", command=self.clear).pack(side="left")

        canvas = tk.Canvas(master)
        sb = tk.Scrollbar(master, orient="vertical", command=canvas.yview)
        self.body = tk.Frame(canvas)
        self.body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.body, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.thumbs = {}
        self.update_view()

    def update_view(self, event=None):
        for w in self.body.winfo_children():
            w.destroy()
        words = self.search_var.get().lower().split()
        rows = self.index
        if words:
            text = (rows["keywords"].astype(str) + " " + rows["summary"].astype(str) + " "
                    + rows["filename"].astype(str)).str.lower()
            rows = rows[text.apply(lambda t: any(w in t for w in words))]
        for _, r in rows.iterrows():
            f = tk.Frame(self.body, relief="groove", borderwidth=1, pady=5)
            f.pack(fill="x", padx=10, pady=10)
            tk.Label(f, text=r["filename"], font=("Helvetica", 13, "bold")).pack(anchor="w", padx=10)
            img = os.path.join(self.folder, r["filename"].replace(".mp4", ".jpg"))
            if os.path.exists(img):
                photo = ImageTk.PhotoImage(Image.open(img).resize((300, 180)))
                self.thumbs[r["filename"]] = photo
                tk.Label(f, image=photo).pack(anchor="w", padx=10, pady=4)
            tk.Label(f, text=r["summary"], wraplength=750, justify="left").pack(anchor="w", padx=10, pady=4)
            tk.Button(f, text="▶ Play", command=lambda n=r["filename"]: self.play(n)).pack(anchor="w", padx=10, pady=5)

    def clear(self):
        self.search_var.set("")
        self.update_view()

    def play(self, name):
        try:
            open_file(os.path.join(self.folder, name))
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Error", f"Cannot open video: {e}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python e_gui.py <library folder with news_index.csv>")
    root = tk.Tk()
    NewsUI(root, sys.argv[1])
    root.mainloop()
