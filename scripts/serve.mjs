import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { extname } from 'node:path'

const types = {
  '.html': 'text/html',
  '.css': 'text/css',
  '.js': 'text/javascript',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.py': 'text/plain',
  '.rs': 'text/plain',
}
const port = Number(process.env.PORT || 4173)
const server = createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost')
  const directoryIndexes = { '/': '/index.html', '/systems/': '/systems/index.html' }
  const path = directoryIndexes[url.pathname] ?? url.pathname
  if (/^\/(index\.html|systems\/placement\.rs|systems\/[a-z0-9_-]+\.(html|js|css|py)|assets\/[a-z0-9-]+\.(css|js|svg)|assets\/katex\/(katex\.min\.(js|css)|fonts\/[\w-]+\.woff2))$/.test(path)) {
    try {
      const data = await readFile(new URL('../docs' + path, import.meta.url))
      res.writeHead(200, {
        'Content-Type': types[extname(path)] + (extname(path) === '.woff2' ? '' : '; charset=utf-8'),
        'Cache-Control': 'no-cache',
      })
      res.end(data)
      return
    } catch (error) {
      if (error.code !== 'ENOENT') console.error(error.message)
    }
  }
  res.writeHead(404)
  res.end('Not found')
})
server.listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${server.address().port}/`))
