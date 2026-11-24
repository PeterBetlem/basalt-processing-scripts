"""Small helpers shared by the registration and reviewer workflows."""
import json
import os
import time
import uuid
from pathlib import Path

# The four scans of the fluid-comparison cohort, in acquisition order.
FLUID_SCANS = ('20230208-160256', '20230209-111213', '20230211-131521', '20230213-165354')


def log(message):
    print(time.strftime('%H:%M:%S') + ' ' + message, flush=True)


def save_json(path, value):
    """Write JSON through a temporary file so an interrupted run leaves no partial file."""
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


class Tee:
    """Write to several streams at once."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()
