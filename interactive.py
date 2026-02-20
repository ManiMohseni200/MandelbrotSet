import pygame
import numpy as np
from numba import njit, prange

@njit(parallel=True)
def compute_mandelbrot_rgb(x_min, x_max, y_min, y_max, width, height, max_iter):
    img = np.zeros((width, height, 3), dtype=np.uint8)
    
    dx = (x_max - x_min) / width
    dy = (y_max - y_min) / height
    
    for x in prange(width):
        re = x_min + x * dx
        for y in range(height):
            im = y_min + y * dy
            c = complex(re, im)
            z = 0j
            n = 0
            
            while abs(z) <= 2 and n < max_iter:
                z = z*z + c
                n += 1
                
            if n == max_iter:
                img[x, y, 0] = 0
                img[x, y, 1] = 0
                img[x, y, 2] = 0
            else:
                img[x, y, 0] = (n * 10) % 256
                img[x, y, 1] = (n * 5) % 256
                img[x, y, 2] = (n * 2) % 256
                
    return img

def main():
    pygame.init()
    width, height = 800, 600
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Interactive Mandelbrot Explorer")

    x_min, x_max = -2.0, 1.0
    y_min, y_max = -1.5, 1.5
    max_iter = 100
    
    clock = pygame.time.Clock()
    running = True
    needs_update = True
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        keys = pygame.key.get_pressed()
        
        w = x_max - x_min
        h = y_max - y_min
        
        move_speed = 0.05 * w
        zoom_speed = 0.05
        
        if keys[pygame.K_w]:
            y_min -= move_speed; y_max -= move_speed
            needs_update = True
        if keys[pygame.K_s]:
            y_min += move_speed; y_max += move_speed
            needs_update = True
        if keys[pygame.K_a]:
            x_min -= move_speed; x_max -= move_speed
            needs_update = True
        if keys[pygame.K_d]:
            x_min += move_speed; x_max += move_speed
            needs_update = True
            
        if keys[pygame.K_q]:
            x_center = (x_min + x_max) / 2
            y_center = (y_min + y_max) / 2
            x_min = x_center - (w / 2) * (1 - zoom_speed)
            x_max = x_center + (w / 2) * (1 - zoom_speed)
            y_min = y_center - (h / 2) * (1 - zoom_speed)
            y_max = y_center + (h / 2) * (1 - zoom_speed)
            needs_update = True
            
        if keys[pygame.K_e]:
            x_center = (x_min + x_max) / 2
            y_center = (y_min + y_max) / 2
            x_min = x_center - (w / 2) * (1 + zoom_speed)
            x_max = x_center + (w / 2) * (1 + zoom_speed)
            y_min = y_center - (h / 2) * (1 + zoom_speed)
            y_max = y_center + (h / 2) * (1 + zoom_speed)
            needs_update = True

        if needs_update:
            rgb_array = compute_mandelbrot_rgb(x_min, x_max, y_min, y_max, width, height, max_iter)
            
            surface = pygame.surfarray.make_surface(rgb_array)
            screen.blit(surface, (0, 0))
            pygame.display.flip()
            
            needs_update = False
            
        clock.tick(30)

    pygame.quit()

if __name__ == "__main__":
    main()