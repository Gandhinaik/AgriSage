import os

project_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(project_dir, "kpp.py"), "r", encoding="utf-8") as app_file:
    exec(app_file.read(), {"__file__": os.path.join(project_dir, "kpp.py")})