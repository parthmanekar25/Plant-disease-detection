# 🪟 Windows Setup Guide

## Quick Answer
✅ **The code will work on Windows with NO changes needed!**

Python code using `pathlib.Path` is cross-platform compatible.

---

## Setup on Windows (3 Steps)

### Step 1: Install Python
1. Download Python 3.9+ from: https://www.python.org/downloads/
2. **Important:** Check "Add Python to PATH" during installation
3. Verify: Open Command Prompt and type:
   ```cmd
   python --version
   ```

### Step 2: Extract and Setup
1. Extract the ZIP file to a folder (e.g., `C:\PlantDisease\`)
2. Open Command Prompt (cmd) or PowerShell
3. Navigate to the folder:
   ```cmd
   cd C:\PlantDisease\Plant disease prediction
   ```

### Step 3: Create Virtual Environment
```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running on Windows

### Test with Dataset Images
```cmd
cd "C:\PlantDisease\Plant disease prediction"
.venv\Scripts\activate
python HOW_TO_USE\test_any_image.py
```

### Upload Your Own Image
```cmd
cd "C:\PlantDisease\Plant disease prediction"
.venv\Scripts\activate
python HOW_TO_USE\upload_image.py
```

**Then enter path like:**
- `C:\Users\YourName\Desktop\plant.jpg`
- Or drag and drop the file into Command Prompt

---

## Key Differences (Handled Automatically)

| Feature | macOS | Windows | Status |
|---------|-------|---------|--------|
| Path separator | `/` | `\` | ✅ Auto-handled by `pathlib` |
| Virtual env activate | `source .venv/bin/activate` | `.venv\Scripts\activate` | ✅ Different command |
| Python command | `python3` | `python` | ✅ Usually just `python` |
| File paths | Case-sensitive | Case-insensitive | ✅ Works fine |

---

## What's Included in ZIP

```
Plant disease prediction/
├── models/
│   ├── pytorch_model.bin       # 9.3 MB - AI model
│   ├── config.json
│   └── plantvillage_labels.txt
├── HOW_TO_USE/
│   ├── test_any_image.py       # Interactive tester
│   ├── upload_image.py         # Upload custom images
│   ├── README.md               # Full guide
│   └── QUICK_START.md
├── data/samples/PlantVillage/  # 41,274 test images
├── requirements.txt            # Dependencies
└── README.md
```

---

## Troubleshooting Windows

**Problem:** "python is not recognized"
**Solution:** Reinstall Python and check "Add to PATH"

**Problem:** Virtual environment won't activate
**Solution:** Use PowerShell and run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**Problem:** Slow model loading
**Solution:** First run downloads model (~9MB), subsequent runs are fast

---

## Windows-Specific Tips

1. **Use PowerShell** instead of Command Prompt (better experience)
2. **Drag and drop** files into terminal to get paths automatically
3. **Antivirus** might scan the model file first time (normal)
4. **GPU Support** (optional): Install CUDA for faster inference

---

## Quick Start Commands (Windows)

```cmd
REM Extract ZIP to C:\PlantDisease\

REM Open PowerShell or Command Prompt
cd "C:\PlantDisease\Plant disease prediction"

REM Setup (one time only)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

REM Run the tester
python HOW_TO_USE\test_any_image.py
```

---

## No Code Changes Needed! ✅

All scripts use `pathlib.Path` which automatically handles:
- Windows paths (`C:\Users\...`)
- macOS/Linux paths (`/Users/...`)
- Path separators (`\` vs `/`)

**Just zip and transfer - it will work!** 🎉
