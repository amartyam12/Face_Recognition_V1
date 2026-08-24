import customtkinter as ctk
import subprocess
import sys

# Configure the modern dark theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class FaceRecognitionLauncher(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Face Recognition System Dashboard")
        self.geometry("900x600")

        # Create tabs to act as the "separate links" for Admin and Client
        self.tabview = ctk.CTkTabview(self, width=850, height=550)
        self.tabview.pack(padx=20, pady=20, expand=True, fill="both")

        self.tabview.add("Admin Page")
        self.tabview.add("Client Page")

        self.build_admin_page()
        self.build_client_page()

    def build_admin_page(self):
        admin_tab = self.tabview.tab("Admin Page")
        
        # 1. ADD USER
        frame_add = ctk.CTkFrame(admin_tab, fg_color="transparent")
        frame_add.pack(pady=20, fill="x", padx=50)
        btn_add = ctk.CTkButton(frame_add, text="Add User", width=200, height=50, font=("Arial", 16),
                                command=lambda: subprocess.Popen([sys.executable, "register_profile2.py"]))
        btn_add.pack(side="left", padx=20)
        lbl_add = ctk.CTkLabel(frame_add, text="When admin select add user it pop up the camera\nand trigger register_profile2.py", justify="left")
        lbl_add.pack(side="left", padx=20)

        # 2. TRAIN MODEL
        frame_train = ctk.CTkFrame(admin_tab, fg_color="transparent")
        frame_train.pack(pady=20, fill="x", padx=50)
        btn_train = ctk.CTkButton(frame_train, text="Train Model", width=200, height=50, font=("Arial", 16),
                                  command=lambda: subprocess.Popen([sys.executable, "register_profile2.py"]))
        btn_train.pack(side="left", padx=20)
        lbl_train = ctk.CTkLabel(frame_train, text="When admin select train model\nit trigger the register_profile2.py", justify="left")
        lbl_train.pack(side="left", padx=20)

        # 3. DELETE USER
        frame_delete = ctk.CTkFrame(admin_tab, fg_color="transparent")
        frame_delete.pack(pady=20, fill="x", padx=50)
        btn_delete = ctk.CTkButton(frame_delete, text="Delete User", width=200, height=50, font=("Arial", 16),
                                   command=lambda: subprocess.Popen([sys.executable, "delete_user.py"]))
        btn_delete.pack(side="left", padx=20)
        lbl_delete = ctk.CTkLabel(frame_delete, text="When the admin select delete user it trigger\nthe delete_user.py (Check terminal for input!)", justify="left")
        lbl_delete.pack(side="left", padx=20)

    def build_client_page(self):
        client_tab = self.tabview.tab("Client Page")

        # Live Camera Display Placeholder Box (matches wireframe)
        cam_frame = ctk.CTkFrame(client_tab, width=700, height=350, fg_color="gray15")
        cam_frame.pack(pady=20)
        cam_frame.pack_propagate(False) # Prevents the frame from shrinking

        lbl_cam = ctk.CTkLabel(cam_frame, text="[ Live Camera Feed ]\nThe OpenCV face tracking window will open externally.", font=("Arial", 18))
        lbl_cam.place(relx=0.5, rely=0.5, anchor="center")

        # Live Camera Trigger Button
        btn_live = ctk.CTkButton(client_tab, text="Live Camera", width=400, height=50, font=("Arial", 16, "bold"),
                                 command=lambda: subprocess.Popen([sys.executable, "live_tracker2.py"]))
        btn_live.pack(pady=10)

        lbl_live = ctk.CTkLabel(client_tab, text="This page will trigger live_tracker2.py (this is for face-recognition).")
        lbl_live.pack()

if __name__ == "__main__":
    app = FaceRecognitionLauncher()
    app.mainloop()