import pickle
import os

DATABASE_FILE = "registered_faces/face_database.pkl"


def load_db():
    """Loads the database dictionary, returns an empty dict if it doesn't exist."""
    if os.path.exists(DATABASE_FILE):
        with open(DATABASE_FILE, "rb") as f:
            return pickle.load(f)
    return {}


def save_db(db_dict):
    """Saves the dictionary back to the .pkl file."""
    # Ensure the folder exists just in case
    os.makedirs(os.path.dirname(DATABASE_FILE), exist_ok=True)
    with open(DATABASE_FILE, "wb") as f:
        pickle.dump(db_dict, f)
    print("\n[SUCCESS] Database updated successfully.")


def list_users():
    """Prints all registered users in the database."""
    face_db = load_db()
    print("\n=== REGISTERED USERS ===")
    if not face_db:
        print("The database is currently empty.")
    else:
        for idx, name in enumerate(face_db.keys(), start=1):
            print(f"{idx}. {name}")
    print("========================\n")


def remove_user():
    """Prompts for a name and removes it from the database."""
    face_db = load_db()

    if not face_db:
        print("\n[ERROR] The database is empty. Nobody to remove.")
        return

    name_to_remove = input("Enter the EXACT name of the user to remove: ").strip()

    if name_to_remove in face_db:
        # Ask for confirmation to prevent accidents
        confirm = (
            input(f"Are you sure you want to delete '{name_to_remove}'? (y/n): ")
            .strip()
            .lower()
        )
        if confirm == "y":
            # Remove the key-value pair from the dictionary
            del face_db[name_to_remove]
            save_db(face_db)
            print(f"User '{name_to_remove}' has been permanently deleted.")
        else:
            print("Deletion cancelled.")
    else:
        print(f"\n[ERROR] User '{name_to_remove}' not found in the database.")
        print("Tip: Use option 1 to list exact names first.")


def main():
    while True:
        print("\n--- FACE DATABASE MANAGER ---")
        print("1. List all registered users")
        print("2. Remove a user")
        print("3. Exit")

        choice = input("Select an option (1-3): ").strip()

        if choice == "1":
            list_users()
        elif choice == "2":
            remove_user()
        elif choice == "3":
            print("Exiting manager...")
            break
        else:
            print("\n[ERROR] Invalid option. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
