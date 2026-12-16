import yfinance as yf

tickers = yf.Tickers('MSFT AAPL GOOG')
print(tickers.tickers["MSFT"].info.get("shortName"))

tickers.tickers['MSFT'].info
data = yf.download(["MSFT", "AAPL", "GOOG"], period="1mo", threads=False)
print(data.tail())