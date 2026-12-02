"""Start target-driven search independently of the original WildOS explorer."""
import runpy


def main():
    from exploration_wildos.search_console import filter_revision_messages
    with filter_revision_messages():
        runpy.run_module("exploration_wildos.search_explore", run_name="__main__")


if __name__ == "__main__":
    main()
