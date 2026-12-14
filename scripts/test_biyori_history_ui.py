from biyori_odds_batch import exacta_history,sync_playwright
with sync_playwright() as p:
 b=p.chromium.launch()
 page=b.new_page()
 html='<table class="odds_table">'
 for a in range(1,7):
  html+=f'<tr><td class="course{a}">{a}</td><td>10分前</td></tr>'
  for n in range(1,7):
   if a!=n:html+=f'<tr><td class="course{n}">{n}</td><td>12.3</td></tr>'
 html+='</table>'
 for ui,status in [('<li><a href="#">2連単</a></li>','verified_relative'),('<select><option value="3">3連単</option><option value="2">2連単</option></select>','verified_relative'),('<button>2連単</button>'*2,'multiple_exacta_controls'),('<p>3連単</p>','no_exacta_label'),('<p>2連単</p>','exacta_label_without_control')]:
  page.set_content(ui+html)
  actual,books=exacta_history(page,lambda:None,lambda:None)
  assert actual==status,(actual,status)
  print(actual)
 b.close()

