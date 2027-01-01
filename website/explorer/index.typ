#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Performance])
#metadata((title: "Performance")) <website-metadata>

#title()

#html.elem("link", attrs: (rel: "stylesheet", href: "app.css"))
#html.elem("div", attrs: (id: "xtx-explorer"))[
  Compare speedup, time and memory use for XtX and base R or NumPy, with or without matrix construction.
  #link("results.csv")[Download the measurements.]
]
#html.elem("script", attrs: (src: "results.js", defer: "defer"))[]
#html.elem("script", attrs: (src: "app.js", defer: "defer"))[]
