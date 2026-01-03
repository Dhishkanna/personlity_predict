import os
import tkinter.font as font
from tkinter import *
from tkinter import filedialog
import nltk

nltk.download('stopwords')
import pandas as pd
from sklearn import linear_model
import fitz  # PyMuPDF
import docx
import re


# ---------------------- RESUME PARSER (RELIABLE) ---------------------- #

def extract_text_from_pdf(path):
    text = ""
    pdf = fitz.open(path)
    for page in pdf:
        text += page.get_text()
    return text


def extract_text_from_docx(path):
    doc = docx.Document(path)
    full_text = "\n".join([para.text for para in doc.paragraphs])
    return full_text


def parse_resume(path):
    """Reads resume text and extracts: name, phone, email, skills"""

    # Extract text
    if path.lower().endswith(".pdf"):
        text = extract_text_from_pdf(path)
    else:
        text = extract_text_from_docx(path)

    # Extract email
    email = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    email = email[0] if email else ""

    # Extract phone
    phone = re.findall(r"\+?\d[\d\-\s]{8,}\d", text)
    phone = phone[0] if phone else ""

    # Basic name assumption (first non-empty line)
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    name = lines[0] if lines else "Unknown"

    # Extract simple skills
    skill_keywords = [
        "python", "java", "c++", "sql", "communication", "leadership",
        "teamwork", "machine learning", "excel", "power bi", "html",
        "css", "javascript", "networking", "data analysis"
    ]

    skills = set()
    for skill in skill_keywords:
        if re.search(r"\b" + re.escape(skill) + r"\b", text, re.I):
            skills.add(skill.title())

    return {
        "name": name,
        "email": email,
        "mobile_number": phone,
        "skills": list(skills)
    }


# ---------------------- TRAINING MODEL ---------------------- #

class train_model:
    def train(self):
        data = pd.read_csv('training_dataset.csv')
        array = data.values

        for i in range(len(array)):
            array[i][0] = 1 if array[i][0] == "Male" else 0

        df = pd.DataFrame(array)

        X = df[[0, 1, 2, 3, 4, 5, 6]].values
        y = df[7].values

        self.mul_lr = linear_model.LogisticRegression(
            multi_class='multinomial',
            solver='newton-cg',
            max_iter=1000
        )
        self.mul_lr.fit(X, y)

    def test(self, test_data):
        test_predict = [int(i) for i in test_data]
        return self.mul_lr.predict([test_predict])[0]


# ---------------------- HELPER ---------------------- #

def check_type(data):
    if isinstance(data, str):
        return data.title()
    if isinstance(data, (list, tuple)):
        return ", ".join([str(i) for i in data])
    return str(data)


# ---------------------- RESULT SCREEN ---------------------- #

def prediction_result(top, aplcnt_name, cv_path, personality_values):
    top.withdraw()

    print("\n############# Candidate Entered Data #############\n")
    print({"Name": aplcnt_name.get(), "CV": cv_path}, personality_values)

    personality = model.test(personality_values)
    print("\nPredicted Personality:", personality)

    # --- Parse Resume ---
    data = parse_resume(cv_path)

    print("\n############# Resume Parsed Data #############\n")
    for k, v in data.items():
        print(k, ":", v)

    # --- GUI OUTPUT ---
    result = Tk()
    result.geometry("{0}x{1}+0+0".format(
        result.winfo_screenwidth(),
        result.winfo_screenheight()))
    result.configure(background='White')

    titleFont = font.Font(family='Arial', size=40, weight='bold')
    Label(result, text="Result - Personality Prediction", fg='green',
          bg='white', font=titleFont, pady=10).pack(fill=BOTH)

    Label(result, text=f"Name: {aplcnt_name.get()}", bg='white',
          anchor='w').pack(fill=BOTH)
    Label(result, text=f"Age: {personality_values[1]}", bg='white',
          anchor='w').pack(fill=BOTH)

    for k, v in data.items():
        Label(result, text=f"{k.title()}: {check_type(v)}",
              bg='white', anchor='w').pack(fill=BOTH)

    Label(result, text=f"Predicted Personality: {personality}",
          bg='white', fg='red', anchor='w').pack(fill=BOTH)

    Button(result, text="Exit", command=result.destroy).pack()

    result.mainloop()


# ---------------------- APPLY SCREEN ---------------------- #

def perdict_person():
    root.withdraw()

    top = Toplevel()
    top.geometry('700x500')
    top.configure(background='black')
    top.title("Apply For A Job")

    titleFont = font.Font(family='Helvetica', size=20, weight='bold')
    Label(top, text="Personality Prediction", fg='red', bg='black',
          font=titleFont, pady=10).pack()

    # Inputs
    Label(top, text="Applicant Name", fg='white', bg='black').place(x=70, y=130)
    sName = Entry(top)
    sName.place(x=450, y=130, width=160)

    Label(top, text="Age", fg='white', bg='black').place(x=70, y=160)
    age = Entry(top)
    age.place(x=450, y=160, width=160)

    Label(top, text="Gender", fg='white', bg='black').place(x=70, y=190)
    gender = IntVar()
    Radiobutton(top, text="Male", variable=gender, value=1).place(x=450, y=190)
    Radiobutton(top, text="Female", variable=gender, value=0).place(x=540, y=190)

    Label(top, text="Upload Resume", fg='white', bg='black').place(x=70, y=220)
    cv = Button(top, text="Select File", command=lambda: OpenFile(cv))
    cv.place(x=450, y=220, width=160)

    # Personality Inputs
    labels = [
        "Openness (1-10)",
        "Neuroticism (1-10)",
        "Conscientiousness (1-10)",
        "Agreeableness (1-10)",
        "Extraversion (1-10)",
    ]
    entries = []

    y_pos = 250
    for text in labels:
        Label(top, text=text, fg='white', bg='black').place(x=70, y=y_pos)
        e = Entry(top)
        e.place(x=450, y=y_pos, width=160)
        entries.append(e)
        y_pos += 30

    openness, neuroticism, conscientiousness, agreeableness, extraversion = entries

    Button(top, text="Submit", bg='red', fg='white', command=lambda:
    prediction_result(
        top, sName, loc, (
            gender.get(), age.get(), openness.get(), neuroticism.get(),
            conscientiousness.get(), agreeableness.get(), extraversion.get()
        ))).place(x=350, y=400, width=200)

    top.mainloop()


# ---------------------- FILE SELECT ---------------------- #

def OpenFile(b4):
    global loc
    name = filedialog.askopenfilename(
        filetypes=(("PDF files", "*.pdf"),
                   ("Word files", "*.docx"), ("All files", "*.*")),
        title="Choose Resume File")
    loc = name
    b4.config(text=os.path.basename(name))


# ---------------------- MAIN ---------------------- #

if __name__ == "__main__":
    model = train_model()
    model.train()

    root = Tk()
    root.geometry('700x500')
    root.configure(background='white')
    root.title("Personality Prediction System")

    titleFont = font.Font(family='Helvetica', size=25, weight='bold')
    Label(root, text="Personality Prediction System", bg='white',
          font=titleFont, pady=30).pack()

    Button(root, text="Predict Personality", bg='black', fg='white',
           width=30, command=perdict_person).place(relx=0.5, rely=0.5, anchor=CENTER)

    root.mainloop()
