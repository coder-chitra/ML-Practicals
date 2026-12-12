Let's create and use a Python virtual environment (`venv`) in **VS Code on Windows** step by step.

## **1. Open your project in VS Code**

Create a project folder, for example:

```
PythonProject/
```

Open it in VS Code:

- File → Open Folder
- Select `PythonProject`
- Open Terminal → New Terminal

## **2. Create a virtual environment**

Run this command in the VS Code terminal:

```
python -m venv venv
```

This creates a virtual environment named `venv`.

Your folder structure will look like:

```
PythonProject/
│
├── venv/
│
└──
```

## **3. Activate the virtual environment**

Since you're using Windows PowerShell, execute:

```
.\venv\Scripts\Activate.ps1
```

Successfully activated

You should see `(venv)` before your terminal path.

For example:

```
(venv) PS C:\Users\YourName\PythonProject>
```

**If PowerShell gives an execution policy error:**

Run:

```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Type `Y` and press Enter. Then activate again.

## **4. Select Python Interpreter in VS Code**

This is important!

1. Press `Ctrl + Shift + P`.
2. Search for `Python: Select Interpreter`.
3. Select your project's interpreter:

```
PythonProject\venv\Scripts\python.exe
```

Now VS Code will use your virtual environment for Python execution.

## **5. Install Python libraries**

For example, install NumPy, Pandas and Matplotlib:

```
pip install numpy pandas matplotlib
```

Check installed libraries:

```
pip list
```

## **6. Create and execute Python code**

Create a file named `main.py`.

```
import numpy as npimport pandas as pdnumbers = np.array([10, 20, 30, 40, 50])print("Array:", numbers)print("Average:", np.mean(numbers))
```

Run:

```
python main.py
```

## **7. Deactivate the virtual environment**

When you're finished:

```
deactivate
```

Your terminal will return to its normal state.

## **Complete command cheat sheet**

**Create environment**

```
python -m venv venv
```

**Activate (Windows PowerShell)**

```
.\venv\Scripts\Activate.ps1
```

**Install libraries**

```
pip install numpy pandas matplotlib
```

**Check installed packages**

```
pip list
```

**Save dependencies**

```
pip freeze > requirements.txt
```

**Install dependencies later**

```
pip install -r requirements.txt
```

**Deactivate**

```
deactivate
```

## **Important: Why do we use venv?**

Suppose you have two projects:

| Project A            | Project B            |
| -------------------- | -------------------- |
| NumPy 1.26           | NumPy 2.0            |
| Pandas 2.0           | Pandas 2.2           |
| Separate environment | Separate environment |

Without virtual environments, different projects can conflict because they may require different library versions.

With `venv`, each project maintains its own Python packages independently.

**My recommendation:** For your Python ML/MLOps practicals, create a separate `venv` for each major project. This keeps your dependencies organized and avoids installation conflicts.
