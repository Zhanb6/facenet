import pickle
from pathlib import Path

from config import DB_FILE_TEMPLATE


def database_path(backbone):
    return Path(DB_FILE_TEMPLATE.format(backbone=backbone))


def load_database(backbone):
    path = database_path(backbone)
    if path.exists():
        with path.open('rb') as f:
            db = pickle.load(f)

        saved_backbone = db.get('__backbone__', None)
        people = {k: v for k, v in db.items() if not k.startswith('__')}

        if saved_backbone is not None and saved_backbone != backbone:
            print(f"⚠  Database mismatch in {path}: '{saved_backbone}' != '{backbone}'")
            print(f"   Starting with an empty database for '{backbone}'.")
            db = {'__backbone__': backbone}
            save_database(db)
            return db

        if saved_backbone is None:
            print("⚠  Legacy database (no backbone tag). Re-enroll recommended.")
            db['__backbone__'] = backbone
            save_database(db)

        print(f"Loaded {len(people)} people from {path}: {list(people.keys())}")
        return db

    print(f"Empty database for '{backbone}'")
    return {'__backbone__': backbone}


def save_database(database):
    backbone = database.get('__backbone__')
    if not backbone:
        raise ValueError("Database is missing '__backbone__' metadata.")

    path = database_path(backbone)
    with path.open('wb') as f:
        pickle.dump(database, f)
    people = {k: v for k, v in database.items() if not k.startswith('__')}
    print(f"Saved {path}: {list(people.keys())}")


def add_person(database, name, embedding):
    add_person_samples(database, name, [embedding])


def add_person_samples(database, name, embeddings):
    if name not in database:
        database[name] = []
    database[name].extend(embedding.flatten() for embedding in embeddings)
    save_database(database)
    people_count = len(database[name])
    print(f"Enrolled: {name} ({people_count} samples)")


def delete_person(database, name):
    """Remove a person from the database by name."""
    if name in database and not name.startswith('__'):
        del database[name]
        save_database(database)
        people = {k: v for k, v in database.items() if not k.startswith('__')}
        print(f"Deleted '{name}' from database.")
        print(f"Remaining: {list(people.keys()) if people else '(empty)'}")
        return True
    else:
        people = {k: v for k, v in database.items() if not k.startswith('__')}
        print(f"'{name}' not found in database.")
        print(f"Available: {list(people.keys()) if people else '(empty)'}")
        return False


def list_people(database):
    """List all people in the database."""
    people = {k: v for k, v in database.items() if not k.startswith('__')}
    if not people:
        print("Database is empty.")
    else:
        print(f"People in database ({len(people)}):")
        for name, vectors in people.items():
            print(f"  - {name} ({len(vectors)} samples)")


def get_people(database):
    """Return dict of people only (no metadata keys)."""
    return {k: v for k, v in database.items() if not k.startswith('__')}
