import customtkinter as ctk
import cv2
from PIL import Image
from backend import FaceEngine

# Set UI Theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class FaceApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Face Recognition System")
        self.geometry("1000x700")

        # Initialize the AI backend
        self.engine = FaceEngine()
        
        # Camera variables
        self.cap = None
        self.is_tracking = False

        # --- TABS ---
        self.tabview = ctk.CTkTabview(self, width=950, height=650)
        self.tabview.pack(padx=20, pady=20, expand=True, fill="both")
        
        self.admin_tab = self.tabview.add("Admin Page")
        self.client_tab = self.tabview.add("Client Page")

        self.build_admin_page()
        self.build_client_page()

    # ==========================================
    # ADMIN PAGE LAYOUT
    # ==========================================
    def build_admin_page(self):
        # 1. ADD USER / TRAIN MODEL
        frame_add = ctk.CTkFrame(self.admin_tab, fg_color="transparent")
        frame_add.pack(pady=30, fill="x", padx=50)
        
        btn_add = ctk.CTkButton(frame_add, text="Add User / Train Model", width=200, height=50, font=("Arial", 16), command=self.open_training_popup)
        btn_add.pack(side="left", padx=20)
        
        lbl_arrow1 = ctk.CTkLabel(frame_add, text=" ➠ ", font=("Arial", 30))
        lbl_arrow1.pack(side="left")
        
        lbl_add = ctk.CTkLabel(frame_add, text="When admin selects this, it prompts for a name,\npops up the camera, and collects 9 angles for training.", justify="left")
        lbl_add.pack(side="left", padx=20)

        # 2. DELETE USER
        frame_delete = ctk.CTkFrame(self.admin_tab, fg_color="transparent")
        frame_delete.pack(pady=30, fill="x", padx=50)
        
        # Changed the command to trigger the new Delete Window
        btn_delete = ctk.CTkButton(frame_delete, text="Delete User", width=200, height=50, font=("Arial", 16), command=self.open_delete_window)
        btn_delete.pack(side="left", padx=20)
        
        lbl_arrow2 = ctk.CTkLabel(frame_delete, text=" ➠ ", font=("Arial", 30))
        lbl_arrow2.pack(side="left")
        
        lbl_delete = ctk.CTkLabel(frame_delete, text="When admin selects delete user, a window appears\nlisting all users with an option to remove them.", justify="left")
        lbl_delete.pack(side="left", padx=20)

    def open_delete_window(self):
        # Opens the newly created interactive list window
        DeleteWindow(self, self.engine)

    def open_training_popup(self):
        if self.is_tracking:
            self.show_message("Error", "Please stop the Client Live Camera first!")
            return

        dialog = ctk.CTkInputDialog(text="Enter new user's name:", title="Register")
        name = dialog.get_input()
        if name:
            TrainingWindow(self, name.strip(), self.engine)

    def show_message(self, title, message):
        popup = ctk.CTkToplevel(self)
        popup.title(title)
        popup.geometry("300x150")
        popup.attributes("-topmost", True)
        ctk.CTkLabel(popup, text=message, wraplength=250).pack(pady=30)
        ctk.CTkButton(popup, text="OK", command=popup.destroy).pack()

    # ==========================================
    # CLIENT PAGE LAYOUT (LIVE TRACKING)
    # ==========================================
    def build_client_page(self):
        self.video_label = ctk.CTkLabel(self.client_tab, text="Camera Offline", bg_color="black", width=640, height=480)
        self.video_label.pack(pady=10)

        self.btn_live = ctk.CTkButton(self.client_tab, text="Start Live Camera", width=400, height=50, font=("Arial", 16, "bold"), command=self.toggle_camera)
        self.btn_live.pack(pady=10)

        lbl_live = ctk.CTkLabel(self.client_tab, text="This page runs the face-recognition tracking directly inside the UI.")
        lbl_live.pack()

    def toggle_camera(self):
        if not self.is_tracking:
            self.cap = cv2.VideoCapture(0)
            self.is_tracking = True
            self.btn_live.configure(text="Stop Live Camera", fg_color="darkred")
            self.update_video_frame()
        else:
            self.is_tracking = False
            self.btn_live.configure(text="Start Live Camera", fg_color=['#3a7ebf', '#1f538d'])
            if self.cap:
                self.cap.release()
            self.video_label.configure(image=None, text="Camera Offline")

    def update_video_frame(self):
        if self.is_tracking and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1) # Mirror effect
                
                faces = self.engine.detect_faces(frame)
                for face in faces:
                    bbox = face.bbox.astype(int)
                    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                    
                    name, score = self.engine.match_face(face.embedding)
                    
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    label = f"{name} ({score:.2f})"
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_frame)
                imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(640, 480))
                
                self.video_label.configure(image=imgtk, text="")
                self.video_label.image = imgtk

            self.after(20, self.update_video_frame)


# ==========================================
# SEPARATE WINDOW FOR DELETING USERS (NEW)
# ==========================================
class DeleteWindow(ctk.CTkToplevel):
    def __init__(self, parent, engine):
        super().__init__(parent)
        self.title("Manage Users")
        self.geometry("450x500")
        self.attributes("-topmost", True)
        self.engine = engine

        lbl_title = ctk.CTkLabel(self, text="Registered Users Database", font=("Arial", 20, "bold"))
        lbl_title.pack(pady=(20, 10))

        # A scrollable frame in case you register a lot of users
        self.scroll_frame = ctk.CTkScrollableFrame(self, width=350, height=350)
        self.scroll_frame.pack(pady=10, padx=20, fill="both", expand=True)

        self.refresh_list()

    def refresh_list(self):
        # Clear the current list UI
        for widget in self.scroll_frame.winfo_children():
            widget.destroy()

        users = list(self.engine.face_db.keys())

        if not users:
            lbl_empty = ctk.CTkLabel(self.scroll_frame, text="Database is empty. No users found.", text_color="gray")
            lbl_empty.pack(pady=20)
            return

        # Build a row for every user in the database
        for username in users:
            row_frame = ctk.CTkFrame(self.scroll_frame, fg_color="gray15")
            row_frame.pack(fill="x", pady=5, padx=5)

            lbl_name = ctk.CTkLabel(row_frame, text=username, font=("Arial", 16))
            lbl_name.pack(side="left", padx=15, pady=10)

            # Note: We use lambda u=username to properly bind the specific name to each button
            btn_del = ctk.CTkButton(row_frame, text="Delete", width=80, fg_color="#8B0000", hover_color="#FF0000",
                                    command=lambda u=username: self.delete_user_action(u))
            btn_del.pack(side="right", padx=15, pady=10)

    def delete_user_action(self, username):
        # Tell the backend to delete the user
        success = self.engine.delete_user(username)
        if success:
            # Instantly refresh the UI list to show they are gone
            self.refresh_list()


# ==========================================
# SEPARATE WINDOW FOR 9-ANGLE TRAINING
# ==========================================
class TrainingWindow(ctk.CTkToplevel):
    def __init__(self, parent, username, engine):
        super().__init__(parent)
        self.title(f"Training: {username}")
        self.geometry("700x650")
        self.attributes("-topmost", True)
        
        self.username = username
        self.engine = engine
        self.embeddings_list = []
        
        self.instructions = [
            "1. Look STRAIGHT at the camera", "2. Turn head slightly LEFT",
            "3. Turn head slightly RIGHT", "4. Look UP slightly",
            "5. Look DOWN slightly", "6. Turn head further LEFT",
            "7. Turn head further RIGHT", "8. Tilt head sideways",
            "9. One more neutral frontal look"
        ]

        self.video_label = ctk.CTkLabel(self, text="", width=640, height=480)
        self.video_label.pack(pady=10)

        self.lbl_instruction = ctk.CTkLabel(self, text=self.instructions[0], font=("Arial", 18, "bold"), text_color="yellow")
        self.lbl_instruction.pack(pady=5)

        self.btn_capture = ctk.CTkButton(self, text="📸 Capture Angle", width=200, height=50, command=self.capture_frame)
        self.btn_capture.pack(pady=10)

        self.cap = cv2.VideoCapture(0)
        self.current_face = None
        self.is_running = True
        
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.update_feed()

    def update_feed(self):
        if self.is_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                
                faces = self.engine.detect_faces(frame)
                self.current_face = faces[0] if len(faces) > 0 else None
                
                if self.current_face is not None:
                    bbox = self.current_face.bbox.astype(int)
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_frame)
                imgtk = ctk.CTkImage(light_image=img, dark_image=img, size=(640, 480))
                
                self.video_label.configure(image=imgtk)
                self.video_label.image = imgtk

            self.after(20, self.update_feed)

    def capture_frame(self):
        if self.current_face is not None:
            self.embeddings_list.append(self.current_face.embedding)
            step = len(self.embeddings_list)
            
            if step == 9:
                self.engine.save_new_user(self.username, self.embeddings_list)
                self.on_close()
            else:
                self.lbl_instruction.configure(text=f"Success! Next: {self.instructions[step]}")
        else:
            self.lbl_instruction.configure(text="No face detected! Try again.", text_color="red")
            self.after(2000, lambda: self.lbl_instruction.configure(text_color="yellow"))

    def on_close(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.destroy()

if __name__ == "__main__":
    app = FaceApp()
    app.mainloop()