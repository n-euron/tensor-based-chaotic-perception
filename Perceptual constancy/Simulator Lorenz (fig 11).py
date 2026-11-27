import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit, QPushButton,
    QGridLayout, QHBoxLayout, QVBoxLayout, QFileDialog
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import QTimer


class LorenzGUI(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Interactive Lorenz Attractor")
        self.resize(1000, 700)

        self.create_widgets()
        self.create_layout()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_system)

        self.running = False
        self.x = self.y = self.z = 0.0
        self.X = []
        self.Y = []
        self.Z = []

        self.startButton.clicked.connect(self.start_simulation)
        self.stopButton.clicked.connect(self.stop_simulation)
        self.continueButton.clicked.connect(self.continue_simulation)
        self.resetButton.clicked.connect(self.reset_simulation)
        self.pdfButton.clicked.connect(self.export_pdf)

    def create_widgets(self):
        self.x0 = QLineEdit("1.0")
        self.y0 = QLineEdit("1.0")
        self.z0 = QLineEdit("1.0")

        self.sigma = QLineEdit("10")
        self.rho = QLineEdit("28")
        self.beta = QLineEdit("2.6666667")
        self.dt = QLineEdit("0.01")

        self.startButton = QPushButton("Start")
        self.stopButton = QPushButton("Stop")
        self.continueButton = QPushButton("Continue")
        self.resetButton = QPushButton("Reset")
        self.pdfButton = QPushButton("Export PDF")

        self.figure = Figure(figsize=(7, 6))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111, projection="3d")

        self.figure.subplots_adjust(
            left=0.05, right=0.90, bottom=0.08, top=0.95
        )

        self.configure_axes()

    def create_layout(self):
        main_layout = QHBoxLayout()
        controls_layout = QGridLayout()

        controls_layout.addWidget(QLabel("Initial x:"), 0, 0)
        controls_layout.addWidget(self.x0, 0, 1)

        controls_layout.addWidget(QLabel("Initial y:"), 1, 0)
        controls_layout.addWidget(self.y0, 1, 1)

        controls_layout.addWidget(QLabel("Initial z:"), 2, 0)
        controls_layout.addWidget(self.z0, 2, 1)

        controls_layout.addWidget(QLabel("Sigma:"), 3, 0)
        controls_layout.addWidget(self.sigma, 3, 1)

        controls_layout.addWidget(QLabel("Rho:"), 4, 0)
        controls_layout.addWidget(self.rho, 4, 1)

        controls_layout.addWidget(QLabel("Beta:"), 5, 0)
        controls_layout.addWidget(self.beta, 5, 1)

        controls_layout.addWidget(QLabel("Time step:"), 6, 0)
        controls_layout.addWidget(self.dt, 6, 1)

        controls_layout.addWidget(self.startButton, 7, 0)
        controls_layout.addWidget(self.stopButton, 7, 1)
        controls_layout.addWidget(self.continueButton, 8, 0)
        controls_layout.addWidget(self.resetButton, 8, 1)
        controls_layout.addWidget(self.pdfButton, 9, 0, 1, 2)

        main_layout.addLayout(controls_layout)
        main_layout.addWidget(self.canvas, stretch=1)

        self.setLayout(main_layout)

    def configure_axes(self):
        self.figure.patch.set_facecolor("white")
        self.ax.set_facecolor("white")

        # White panes
        self.ax.xaxis.set_pane_color((1, 1, 1, 1))
        self.ax.yaxis.set_pane_color((1, 1, 1, 1))
        self.ax.zaxis.set_pane_color((1, 1, 1, 1))

        # Axis labels
        self.ax.set_xlabel("x", fontsize=28, fontweight="bold", labelpad=10)
        self.ax.set_ylabel("y", fontsize=28, fontweight="bold", labelpad=10)
        self.ax.set_zlabel("z", fontsize=28, fontweight="bold", labelpad=0)

        # Hide tick numbers
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_zticks([])

        # Hide grid lines
        self.ax.set_axis_on()
        self.ax.grid(False)
        # Cube limits
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        z0, z1 = self.ax.get_zlim()

        # 1. Vertical edges (parallel to z-axis)

        self.ax.plot([x0,x0], [y0,y0], [z0,z1], color="black", linewidth=0.05)
        self.ax.plot([x0,x0], [y1,y1], [z0,z1], color="black", linewidth=0.05)
        self.ax.plot([x1,x1], [y0,y0], [z0,z1], color="black", linewidth=0.05)
        self.ax.plot([x1,x1], [y1,y1], [z0,z1], color="black", linewidth=0.05)

        # 2. Edges parallel to x-axis
        self.ax.plot([x0,x1], [y0,y0], [z0,z0], color="black", linewidth=0.05)
        self.ax.plot([x0,x1], [y1,y1], [z0,z0], color="black", linewidth=0.05)
        self.ax.plot([x0,x1], [y0,y0], [z1,z1], color="black", linewidth=0.05)
        self.ax.plot([x0,x1], [y1,y1], [z1,z1], color="black", linewidth=0.05)

        # 3. Edges parallel to y-axis
        self.ax.plot([x0,x0], [y0,y1], [z0,z0], color="black", linewidth=0.05)
        self.ax.plot([x1,x1], [y0,y1], [z0,z0], color="black", linewidth=0.05)
        self.ax.plot([x0,x0], [y0,y1], [z1,z1], color="black", linewidth=0.05)
        self.ax.plot([x1,x1], [y0,y1], [z1,z1], color="black", linewidth=0.05)

   

        # Set viewing angle
        self.ax.view_init(elev=22, azim=-40)

    def start_simulation(self):
        try:
            self.x = float(self.x0.text())
            self.y = float(self.y0.text())
            self.z = float(self.z0.text())

            self.X = [self.x]
            self.Y = [self.y]
            self.Z = [self.z]

            self.running = True
            self.timer.start(10)

        except ValueError:
            print("Please enter valid numerical values.")

    def stop_simulation(self):
        self.running = False
        self.timer.stop()

    def continue_simulation(self):
        if not self.running:
            self.running = True
            self.timer.start(10)

    def reset_simulation(self):
        self.stop_simulation()

        self.x = self.y = self.z = 0.0
        self.X = []
        self.Y = []
        self.Z = []

        self.ax.cla()
        self.configure_axes()
        self.canvas.draw()

    def update_system(self):
        if not self.running:
            return

        try:
            sigma = float(self.sigma.text())
            rho = float(self.rho.text())
            beta = float(self.beta.text())
            dt = float(self.dt.text())

            if dt <= 0:
                raise ValueError

        except ValueError:
            self.stop_simulation()
            print("Please enter valid parameter values.")
            return

        # Lorenz equations
        dx = sigma * (self.y - self.x)
        dy = self.x * (rho - self.z) - self.y
        dz = self.x * self.y - beta * self.z

        # Euler integration
        self.x += dt * dx
        self.y += dt * dy
        self.z += dt * dz

        self.X.append(self.x)
        self.Y.append(self.y)
        self.Z.append(self.z)

        self.redraw()

    def redraw(self):
        self.ax.cla()

        if len(self.X) > 1:
            self.ax.plot(
                self.X, self.Y, self.Z,
                color="black", linewidth=2.5
            )

        # Initial point (green)
        self.ax.plot(
            self.X[0], self.Y[0], self.Z[0],
            marker="o",
            color="green",
            markersize=7,
            markeredgecolor="green",
            markeredgewidth=0.8
            )

        # Final point (red)
        self.ax.plot(
            self.X[-1], self.Y[-1], self.Z[-1],
            marker="o",
            color="red",
            markersize=7,
            markeredgecolor="red",
            markeredgewidth=0.8
            )

        self.configure_axes()
        self.canvas.draw_idle()

    def export_pdf(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export Lorenz Attractor", "",
            "PDF Files (*.pdf)"
        )

        if filename:
            if not filename.lower().endswith(".pdf"):
                filename += ".pdf"

            self.figure.savefig(
                filename,
                format="pdf",
                bbox_inches="tight"
            )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = LorenzGUI()
    window.show()
    sys.exit(app.exec_())