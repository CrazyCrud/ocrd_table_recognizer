import click
from ocrd.decorators import ocrd_cli_options, ocrd_cli_wrap_processor
from .segment import OcrdTableRecognizer


@click.command()
@ocrd_cli_options
def ocrd_table_recognizer(*args, **kwargs):
    """
    CLI entrypoint for ocrd-table-recognizer.
    """

    return ocrd_cli_wrap_processor(OcrdTableRecognizer, *args, **kwargs)


if __name__ == "__main__":
    ocrd_table_recognizer()
