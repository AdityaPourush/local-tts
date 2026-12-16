import typer

app = typer.Typer(help="Local, offline text to speech pipeline")

@app.callback()
def callback() -> None:
    """Options shared by all subcommand will live here."""

@app.command()
def generate() -> None:
    """Generate speech audio from a text file."""
    print("generate command is live")

def main() -> None:
    app()

if __name__ == "__main__":
    main()
