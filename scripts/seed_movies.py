"""Load sample movies into assistant_movies. Safe to run again: existing movies are skipped.

Run from the project root:  python -m scripts.seed_movies
"""
import os

from app.db.database import connection, verify_and_migrate

DB_PATH = os.environ.get("DB_PATH", "./data/veltrix.db")

# (title, year, director, genres, actors, plot)
MOVIES = [
    ("Inception", 2010, "Christopher Nolan", "Sci-Fi, Thriller",
     "Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page",
     "A thief who steals secrets from dreams is asked to plant an idea instead."),
    ("Interstellar", 2014, "Christopher Nolan", "Sci-Fi, Drama",
     "Matthew McConaughey, Anne Hathaway, Jessica Chastain",
     "Astronauts travel through a wormhole to find a new home for humanity."),
    ("3 Idiots", 2009, "Rajkumar Hirani", "Comedy, Drama",
     "Aamir Khan, R. Madhavan, Sharman Joshi",
     "Two friends search for their old college roommate and remember their engineering days."),
    ("Baahubali: The Beginning", 2015, "S. S. Rajamouli", "Action, Fantasy",
     "Prabhas, Rana Daggubati, Anushka Shetty",
     "A young man discovers his royal origins and is drawn into a battle for a kingdom."),
    ("The Shawshank Redemption", 1994, "Frank Darabont", "Drama",
     "Tim Robbins, Morgan Freeman",
     "A banker sentenced to life in prison forms a lasting friendship and plans his freedom."),
]


def main() -> None:
    verify_and_migrate(DB_PATH)  # creates assistant_movies if it isn't there yet
    with connection(DB_PATH) as conn:
        before = conn.total_changes
        conn.executemany(
            "INSERT OR IGNORE INTO assistant_movies (title, year, director, genres, actors, plot) "
            "VALUES (?, ?, ?, ?, ?, ?)", MOVIES)
        print(f"added {conn.total_changes - before} movies")


if __name__ == "__main__":
    main()