"""
This is a very simple profile that configures CloudLab with the following:

1. 1 node
2. 8 cores
3. 16 GB of RAM
4. 10 GB of disk space

Instructions:
Wait for the profile instance to start, then click on the node in the topology and choose the `shell` menu item. 
"""

import geni.portal as portal
import geni.rspec.pg as pg

# Create a portal context to talk with the GENI AM
pc = portal.Context()

# Create a Request object to start building the RSpec
request = pc.makeRequestRSpec()

# We want a single node RawPC with 8 cores, 16 GB of RAM, and 10 GB of disk space
node = request.RawPC("node")
node.disk_image = "urn:publicid:IDN+emulab.net+image+emulab-ops:UBUNTU24-64-STD"
node.addHardware(pg.Hardware(type="pc", arch="amd64", cores=8, ram=16*1024, disk=10*1024))

# We want to install the necessary dependencies, and ensure we are up to date
node.addService(pg.Execute(shell="bash", command="cd /local/llqm && sudo git pull && sudo ./docker/install_apt.sh && sudo ./docker/install_python.sh"))

# Invoke the main benchmark script
node.addService(pg.Execute(shell="bash", command="cd /local/llqm && sudo ./docker/entry.sh"))

# Print the RSpec to the enclosing page.
pc.printRequestRSpec(request)
