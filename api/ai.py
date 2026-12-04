"""Vercel Python serverless entrypoint for /api/ai."""

from http.server import BaseHTTPRequestHandler
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import handle_get, send_json, serve_api_post


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        status, data = handle_get()
        send_json(self, status, data)

    def do_POST(self):
        serve_api_post(self)
