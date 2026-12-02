import socket
import sys

socket.getfqdn = lambda name="": name or socket.gethostname()
from torch.distributed.run import main  # noqa: E402

sys.argv[0] = "torchrun"
main()
