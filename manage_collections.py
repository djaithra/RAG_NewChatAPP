import chromadb
from pathlib import Path


BASE_STORE = Path("./vector_data_store")


def _pick_store() -> Path | None:
    stores = sorted(d for d in BASE_STORE.iterdir() if d.is_dir()) if BASE_STORE.is_dir() else []
    if not stores:
        print(f"No store directories found under '{BASE_STORE}'.")
        return None

    print("Available stores:")
    for idx, s in enumerate(stores, start=1):
        print(f"  {idx}. {s.name}")

    try:
        choice = int(input("Select a store by number: "))
        if choice < 1 or choice > len(stores):
            print("Invalid selection.")
            return None
    except ValueError:
        print("Please enter a valid number.")
        return None

    return stores[choice - 1]


def main():
    store_path = _pick_store()
    if store_path is None:
        return

    client = chromadb.PersistentClient(path=str(store_path))

    collections = client.list_collections()
    if not collections:
        print(f"No collections found in '{store_path.name}'.")
        return

    print(f"\nCollections in '{store_path.name}':")
    for idx, c in enumerate(collections, start=1):
        print(f"  {idx}. {c.name}")

    try:
        choice = int(input("Enter the number of the collection to preview/delete: "))
        if choice < 1 or choice > len(collections):
            print("Invalid selection.")
            return
    except ValueError:
        print("Please enter a valid number.")
        return

    selected_collection = collections[choice - 1].name
    print(f"\nYou selected: {selected_collection}")

    collection = client.get_collection(name=selected_collection)
    items = collection.get(limit=5)
    if items and items.get("ids"):
        print("\nPreview of collection contents (up to 5 items):")
        for idx, doc in enumerate(items["documents"], start=1):
            print(f"  {idx}. ID: {items['ids'][idx-1]} | Document: {doc}")
    else:
        print("\nCollection is empty.")

    confirm = input(f"\nAre you sure you want to delete '{selected_collection}'? (yes/no): ").strip().lower()
    if confirm == "yes":
        client.delete_collection(name=selected_collection)
        print(f"Collection '{selected_collection}' has been deleted.")
    else:
        print("Deletion cancelled.")


if __name__ == "__main__":
    main()
