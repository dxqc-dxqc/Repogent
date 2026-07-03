import sys
from PyQt6.QtWidgets import QApplication
from ui.main_window import MainWindow

# 注意：如果像你原本的目录结构放在根目录下，直接 import ui
#from ui import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())